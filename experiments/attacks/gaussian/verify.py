"""Verify Gaussian baseline outputs without assuming a learned template."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path
from typing import Any, Dict, List


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def wav_info(path: Path) -> Dict[str, int]:
    with wave.open(str(path), "rb") as wav_file:
        return {
            "sample_rate": wav_file.getframerate(),
            "num_samples": wav_file.getnframes(),
            "channels": wav_file.getnchannels(),
            "sample_width": wav_file.getsampwidth(),
        }


def verify_run(run_dir: Path, splits: List[str]) -> Dict[str, Any]:
    config = read_json(run_dir / "config.json")
    run_summary = read_json(run_dir / "run_summary.json")
    target_duty_cycle = float(config["duty_cycle"])
    errors: List[str] = []
    checked_files = 0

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
                out_info = wav_info(out_path)
                clean_info = wav_info(clean_path)
                if out_info["sample_rate"] != clean_info["sample_rate"]:
                    errors.append(f"Sample-rate mismatch: {out_path}")
                if out_info["num_samples"] != clean_info["num_samples"]:
                    errors.append(f"Sample-count mismatch: {out_path}")
                if out_info["channels"] != 1 or out_info["sample_width"] != 2:
                    errors.append(f"Unexpected output WAV format: {out_path}")

                num_samples = int(row["num_samples"])
                expected_active = int(round(num_samples * target_duty_cycle))
                if int(row.get("attack_active_samples", -1)) != expected_active:
                    errors.append(f"Active-sample count mismatch: {out_path}")
                if int(row.get("attack_suppressed_samples", -1)) != num_samples - expected_active:
                    errors.append(f"Suppressed-sample count mismatch: {out_path}")
                if row.get("attack", {}).get("type") != "gaussian_noise_random_suppression":
                    errors.append(f"Unexpected attack metadata: {out_path}")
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
        "checked_files": checked_files,
        "target_duty_cycle": target_duty_cycle,
        "target_suppression_ratio": 1.0 - target_duty_cycle,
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
