"""Verify shared-layout outputs from the DeepSpeech targeted attack."""

from __future__ import annotations

import argparse
import json
import math
import wave
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from produce_attack_audio.data_io import read_audio_mono
from experiments.attacks.audio_adversarial_examples.shared_generate import (
    ATTACK_TYPE,
    compute_audio_metrics,
    normalized_phrase,
)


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


def floats_match(left: float, right: float, tolerance: float = 1e-6) -> bool:
    if math.isinf(left) or math.isinf(right):
        return left == right
    if math.isnan(left) or math.isnan(right):
        return False
    return abs(left - right) <= tolerance


def verify_run(
    run_dir: Path,
    splits: List[str],
    require_source_target_success: bool,
) -> Dict[str, Any]:
    config = read_json(run_dir / "config.json")
    run_summary = read_json(run_dir / "run_summary.json")
    target_phrase = normalized_phrase(str(config["target_phrase"]))
    errors: List[str] = []
    checked_files = 0
    target_hits = 0
    max_metric_error = 0.0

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
                output_path = dataset_dir / str(row["audio_path"])
                clean_path = Path(str(row["clean_audio_path"]))
                if not output_path.is_file():
                    errors.append(f"Missing adversarial WAV: {output_path}")
                    continue
                if not clean_path.is_file():
                    errors.append(f"Missing clean WAV: {clean_path}")
                    continue
                output_info = wav_info(output_path)
                clean_info = wav_info(clean_path)
                if output_info["sample_rate"] != clean_info["sample_rate"]:
                    errors.append(f"Sample-rate mismatch: {output_path}")
                if output_info["num_samples"] != clean_info["num_samples"]:
                    errors.append(f"Sample-count mismatch: {output_path}")
                if output_info["channels"] != 1 or output_info["sample_width"] != 2:
                    errors.append(f"Unexpected output WAV format: {output_path}")

                clean, clean_rate = read_audio_mono(clean_path)
                adversarial, adversarial_rate = read_audio_mono(output_path)
                if clean_rate != adversarial_rate or clean.shape != adversarial.shape:
                    errors.append(f"Decoded waveform mismatch: {output_path}")
                    continue
                metrics = compute_audio_metrics(clean, adversarial)
                for key in (
                    "perturbation_rms",
                    "perturbation_linf",
                    "snr_db_measured_global",
                    "clipped_fraction",
                ):
                    actual = float(metrics[key])
                    stored = float(row[key])
                    if math.isfinite(actual) and math.isfinite(stored):
                        max_metric_error = max(max_metric_error, abs(actual - stored))
                    if not floats_match(actual, stored):
                        errors.append(f"Metric mismatch ({key}): {output_path}")

                attack = row.get("attack", {})
                if attack.get("type") != ATTACK_TYPE:
                    errors.append(f"Unexpected attack metadata: {output_path}")
                decoded_target = normalized_phrase(
                    str(attack.get("source_adversarial_transcript", ""))
                )
                stored_success = bool(attack.get("source_target_success"))
                actual_success = decoded_target == target_phrase
                if stored_success != actual_success:
                    errors.append(f"Source-success flag mismatch: {output_path}")
                if actual_success:
                    target_hits += 1
                elif require_source_target_success:
                    errors.append(f"Source target not achieved: {output_path}")
                checked_files += 1

    expected_total = int(run_summary.get("total", -1))
    if expected_total != checked_files:
        errors.append(
            f"run_summary total {expected_total} != checked files {checked_files}"
        )
    expected_hits = int(run_summary.get("source_target_successes", -1))
    if expected_hits != target_hits:
        errors.append(
            f"run_summary target hits {expected_hits} != verified hits {target_hits}"
        )
    result = {
        "run_dir": str(run_dir),
        "splits": splits,
        "target_phrase": target_phrase,
        "checked_files": checked_files,
        "source_target_successes": target_hits,
        "source_target_success_rate": (
            float(target_hits / checked_files) if checked_files else None
        ),
        "require_source_target_success": require_source_target_success,
        "max_absolute_metric_error": max_metric_error,
        "errors": errors,
        "ok": not errors,
    }
    verification_dir = run_dir / "verification"
    verification_dir.mkdir(parents=True, exist_ok=True)
    write_path = verification_dir / "verification_summary.json"
    write_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["test"])
    parser.add_argument("--require-source-target-success", action="store_true")
    args = parser.parse_args()
    result = verify_run(
        args.run_dir.expanduser().resolve(),
        args.splits,
        args.require_source_target_success,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
