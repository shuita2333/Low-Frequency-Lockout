"""Verify PNL outputs by reconstructing each matched-budget perturbation."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from produce_attack_audio.data_io import read_audio_mono
from experiments.attacks.pnl.generate import (
    ATTACK_TYPE,
    DEFAULT_REGISTRY,
    load_noise_source,
    prepare_perturbation,
    signal_rms,
)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def read_pcm16_mono(path: Path) -> Tuple[np.ndarray, Dict[str, int]]:
    with wave.open(str(path), "rb") as wav_file:
        info = {
            "sample_rate": wav_file.getframerate(),
            "num_samples": wav_file.getnframes(),
            "channels": wav_file.getnchannels(),
            "sample_width": wav_file.getsampwidth(),
        }
        pcm = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype="<i2")
    return pcm, info


def expected_pcm16(clean: np.ndarray, perturbation: np.ndarray) -> np.ndarray:
    adversarial = np.clip(
        clean.astype(np.float64) + perturbation.astype(np.float64),
        -1.0,
        1.0,
    ).astype(np.float32)
    return (adversarial * 32767.0).round().astype(np.int16)


def verify_run(run_dir: Path, splits: List[str]) -> Dict[str, Any]:
    config = read_json(run_dir / "config.json")
    run_summary = read_json(run_dir / "run_summary.json")
    profile = str(config["noise_profile"])
    target_rms = float(config["noise_rms"])
    attack_sample_rate = int(config["attack_sample_rate"])
    registry_path = Path(str(config.get("noise_registry", DEFAULT_REGISTRY)))
    source, source_info = load_noise_source(
        registry_path,
        profile,
        attack_sample_rate,
    )
    errors: List[str] = []
    checked_files = 0
    max_budget_error = 0.0

    configured_sha256 = str(config.get("source", {}).get("source_sha256", ""))
    if configured_sha256 != source_info["source_sha256"]:
        errors.append(
            "Configured source checksum does not match the bundled noise source"
        )

    for split in splits:
        split_dir = run_dir / "adv" / split
        if not split_dir.is_dir():
            errors.append(f"Missing split output: {split_dir}")
            continue
        for dataset_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            manifest = dataset_dir / "metadata.jsonl"
            if not manifest.is_file():
                errors.append(f"Missing manifest: {manifest}")
                continue
            rows = read_jsonl(manifest)
            wavs = sorted((dataset_dir / "audio").glob("*.wav"))
            if len(rows) != len(wavs):
                errors.append(
                    f"{dataset_dir}: manifest rows {len(rows)} != WAVs {len(wavs)}"
                )

            for row in rows:
                out_path = dataset_dir / str(row["audio_path"])
                clean_path = Path(str(row["clean_audio_path"]))
                if not out_path.is_file():
                    errors.append(f"Missing adversarial WAV: {out_path}")
                    continue
                if not clean_path.is_file():
                    errors.append(f"Missing clean WAV: {clean_path}")
                    continue

                clean, clean_rate = read_audio_mono(clean_path)
                actual_pcm, out_info = read_pcm16_mono(out_path)
                if clean_rate != attack_sample_rate:
                    errors.append(f"Clean sample-rate mismatch: {clean_path}")
                    continue
                if out_info["sample_rate"] != clean_rate:
                    errors.append(f"Output sample-rate mismatch: {out_path}")
                if out_info["num_samples"] != clean.size:
                    errors.append(f"Output sample-count mismatch: {out_path}")
                if out_info["channels"] != 1 or out_info["sample_width"] != 2:
                    errors.append(f"Unexpected output WAV format: {out_path}")

                record_seed = int(row["attack_record_seed"])
                perturbation, budget_stats = prepare_perturbation(
                    source,
                    clean.size,
                    target_rms,
                    record_seed,
                )
                budget_error = abs(signal_rms(perturbation) - target_rms)
                max_budget_error = max(max_budget_error, budget_error)
                if budget_error > 1e-6:
                    errors.append(
                        f"RMS budget mismatch ({budget_error:.3e}): {out_path}"
                    )
                if int(row.get("attack_source_offset_samples", -1)) != int(
                    budget_stats["source_offset_samples"]
                ):
                    errors.append(f"Source offset mismatch: {out_path}")
                metadata_rms = float(
                    row.get("attack_perturbation_rms_pre_clip", float("nan"))
                )
                if not np.isfinite(metadata_rms) or abs(metadata_rms - target_rms) > 1e-6:
                    errors.append(f"Metadata RMS budget mismatch: {out_path}")
                attack = row.get("attack", {})
                if attack.get("type") != ATTACK_TYPE or attack.get(
                    "noise_profile"
                ) != profile:
                    errors.append(f"Unexpected attack metadata: {out_path}")

                reconstructed_pcm = expected_pcm16(clean, perturbation)
                if actual_pcm.shape != reconstructed_pcm.shape or not np.array_equal(
                    actual_pcm,
                    reconstructed_pcm,
                ):
                    errors.append(f"PCM reconstruction mismatch: {out_path}")
                for key in (
                    "snr_db_measured_global",
                    "clipped_fraction",
                    "audio_stats_perturbation",
                    "audio_stats_adversarial",
                ):
                    if key not in row:
                        errors.append(f"Missing {key}: {out_path}")
                checked_files += 1

    expected_total = int(run_summary.get("total", -1))
    if expected_total != checked_files:
        errors.append(
            f"run_summary total {expected_total} != checked files {checked_files}"
        )
    result = {
        "run_dir": str(run_dir),
        "splits": splits,
        "noise_profile": profile,
        "source_corpus_id": source_info["corpus_id"],
        "source_sha256": source_info["source_sha256"],
        "checked_files": checked_files,
        "target_perturbation_rms_pre_clip": target_rms,
        "max_absolute_rms_budget_error": max_budget_error,
        "pcm_reconstruction": "exact_int16",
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
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["test"])
    args = parser.parse_args()
    result = verify_run(args.run_dir.expanduser().resolve(), args.splits)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
