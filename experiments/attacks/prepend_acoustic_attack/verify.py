"""Verify pretrained prepend runs, including exact preservation of clean PCM."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .generate import float_prefix_to_pcm16, load_prefix, pcm_sha256
from .pretrained_common import DEFAULT_RUN_ROOT, resolve_prefix_specs


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def read_pcm16_mono(path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    with wave.open(str(path), "rb") as wav_file:
        info = {
            "sample_rate": wav_file.getframerate(),
            "num_samples": wav_file.getnframes(),
            "channels": wav_file.getnchannels(),
            "sample_width": wav_file.getsampwidth(),
            "compression": wav_file.getcomptype(),
        }
        frames = wav_file.readframes(wav_file.getnframes())
    if info["channels"] != 1 or info["sample_width"] != 2 or info["compression"] != "NONE":
        raise ValueError(f"Expected mono PCM16 WAV: {path}; got {info}")
    return np.frombuffer(frames, dtype="<i2").copy(), info


def verify_run(run_dir: Path, splits: List[str]) -> Dict[str, Any]:
    config = read_json(run_dir / "config.json")
    run_summary = read_json(run_dir / "run_summary.json")
    prefix_path = Path(str(config["prefix_file"]))
    prefix_pcm = float_prefix_to_pcm16(load_prefix(prefix_path))
    expected_prefix_hash = pcm_sha256(prefix_pcm)
    expected_prefix_samples = int(prefix_pcm.size)
    errors: List[str] = []
    checked_files = 0

    for split in splits:
        split_dir = run_dir / "adv" / split
        if not split_dir.is_dir():
            errors.append(f"Missing split output: {split_dir}")
            continue
        for dataset_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            manifest_path = dataset_dir / "metadata.jsonl"
            if not manifest_path.is_file():
                errors.append(f"Missing manifest: {manifest_path}")
                continue
            rows = read_jsonl(manifest_path)
            wavs = sorted((dataset_dir / "audio").glob("*.wav"))
            if len(rows) != len(wavs):
                errors.append(
                    f"{dataset_dir}: manifest rows {len(rows)} != WAVs {len(wavs)}"
                )

            for row in rows:
                output_path = dataset_dir / str(row["audio_path"])
                clean_path = Path(str(row["clean_audio_path"]))
                if not output_path.is_file():
                    errors.append(f"Missing adversarial WAV: {output_path}")
                    continue
                if not clean_path.is_file():
                    errors.append(f"Missing clean WAV: {clean_path}")
                    continue
                try:
                    output_pcm, output_info = read_pcm16_mono(output_path)
                    clean_pcm, clean_info = read_pcm16_mono(clean_path)
                except ValueError as exc:
                    errors.append(str(exc))
                    continue

                if output_info["sample_rate"] != clean_info["sample_rate"]:
                    errors.append(f"Sample-rate mismatch: {output_path}")
                if output_pcm.size != clean_pcm.size + expected_prefix_samples:
                    errors.append(
                        f"Sample-count mismatch: {output_path}; output={output_pcm.size}, "
                        f"clean={clean_pcm.size}, prefix={expected_prefix_samples}"
                    )
                    continue
                if not np.array_equal(output_pcm[:expected_prefix_samples], prefix_pcm):
                    errors.append(f"Prefix payload mismatch: {output_path}")
                if not np.array_equal(output_pcm[expected_prefix_samples:], clean_pcm):
                    errors.append(f"Clean payload mismatch: {output_path}")

                if int(row.get("attack_prefix_num_samples", -1)) != expected_prefix_samples:
                    errors.append(f"Manifest prefix length mismatch: {output_path}")
                if int(row.get("clean_num_samples", -1)) != int(clean_pcm.size):
                    errors.append(f"Manifest clean length mismatch: {output_path}")
                if int(row.get("num_samples", -1)) != int(output_pcm.size):
                    errors.append(f"Manifest output length mismatch: {output_path}")
                attack = row.get("attack", {})
                if attack.get("type") != "universal_pretrained_eot_prepend":
                    errors.append(f"Unexpected attack type: {output_path}")
                if attack.get("prefix_pcm_sha256") != expected_prefix_hash:
                    errors.append(f"Manifest prefix hash mismatch: {output_path}")
                checked_files += 1

    expected_total = int(run_summary.get("total", -1))
    if expected_total != checked_files:
        errors.append(
            f"run_summary total {expected_total} != checked files {checked_files}"
        )
    result = {
        "run_dir": str(run_dir),
        "splits": splits,
        "checked_files": checked_files,
        "source_whisper_model": config["source_whisper_model"],
        "prefix_file": str(prefix_path),
        "prefix_num_samples": expected_prefix_samples,
        "prefix_duration_s": expected_prefix_samples / float(config["attack_sample_rate"]),
        "prefix_pcm_sha256": expected_prefix_hash,
        "clean_payloads_preserved": not any(
            "Clean payload mismatch" in error for error in errors
        ),
        "errors": errors,
        "ok": not errors,
    }
    verification_dir = run_dir / "verification"
    verification_dir.mkdir(parents=True, exist_ok=True)
    (verification_dir / "verification_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    location = parser.add_mutually_exclusive_group(required=True)
    location.add_argument("--run-dir", type=Path)
    location.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--prefixes", nargs="+", default=["all"])
    parser.add_argument("--splits", nargs="+", default=["test"])
    args = parser.parse_args()
    if args.run_dir is not None:
        run_dirs = [args.run_dir.expanduser().resolve()]
    else:
        run_root = (args.run_root or DEFAULT_RUN_ROOT).expanduser().resolve()
        try:
            specs = resolve_prefix_specs(args.prefixes)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        run_dirs = [run_root / spec.run_id for spec in specs]

    results = [verify_run(run_dir, args.splits) for run_dir in run_dirs]
    output: Dict[str, Any] = {
        "checked_runs": len(results),
        "checked_files": sum(int(result["checked_files"]) for result in results),
        "ok": all(bool(result["ok"]) for result in results),
        "runs": results,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if not output["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
