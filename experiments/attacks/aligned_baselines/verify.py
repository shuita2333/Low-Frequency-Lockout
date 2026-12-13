"""Verify low-frequency-schedule-aligned Gaussian/PNL run artifacts."""

from __future__ import annotations

import argparse
import json
import math
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from produce_attack_audio.data_io import read_audio_mono
from experiments.attacks.aligned_baselines.generate import (
    ATTACK_TYPE,
    prepare_perturbation,
    sha256_array,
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
        clean.astype(np.float64) + perturbation.astype(np.float64), -1.0, 1.0
    ).astype(np.float32)
    return (adversarial * 32767.0).round().astype(np.int16)


def close(left: float, right: float, tolerance: float = 1e-6) -> bool:
    if math.isinf(left) or math.isinf(right):
        return left == right
    return abs(left - right) <= tolerance


def verify_run(run_dir: Path, splits: List[str]) -> Dict[str, Any]:
    config = read_json(run_dir / "config.json")
    run_summary = read_json(run_dir / "run_summary.json")
    template_summary = read_json(run_dir / "templates/template_summary.json")
    template = np.load(run_dir / "templates/global_template.npy", allow_pickle=False)
    template = np.asarray(template, dtype=np.float32).reshape(-1)
    envelope = np.load(
        run_dir / "templates/activity_envelope.npy", allow_pickle=False
    )
    envelope = np.asarray(envelope, dtype=np.float32).reshape(-1)
    target_rms = float(config["target_rms"])
    sample_rate = int(config["attack_sample_rate"])
    profile = str(config["control_profile"])
    alignment = dict(config["alignment"])
    errors: List[str] = []
    checked_files = 0
    max_budget_error = 0.0

    if template.size != int(alignment["num_samples"]):
        errors.append("Template length differs from reference alignment")
    if envelope.shape != template.shape:
        errors.append("Activity envelope/template shape mismatch")
    if sha256_array(template) != template_summary["template_array_sha256"]:
        errors.append("Template array checksum mismatch")
    if sha256_array(envelope) != template_summary[
        "activity_envelope_array_sha256"
    ]:
        errors.append("Activity envelope checksum mismatch")
    if not close(signal_rms(template), target_rms):
        errors.append("Global aligned template RMS mismatch")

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
                if not out_path.is_file() or not clean_path.is_file():
                    errors.append(f"Missing clean/adversarial WAV: {out_path}")
                    continue
                clean, clean_rate = read_audio_mono(clean_path)
                actual_pcm, out_info = read_pcm16_mono(out_path)
                if clean_rate != sample_rate or out_info["sample_rate"] != sample_rate:
                    errors.append(f"Sample-rate mismatch: {out_path}")
                if out_info["num_samples"] != clean.size:
                    errors.append(f"Sample-count mismatch: {out_path}")
                if out_info["channels"] != 1 or out_info["sample_width"] != 2:
                    errors.append(f"Unexpected output WAV format: {out_path}")

                perturbation, budget = prepare_perturbation(
                    template, clean.size, target_rms
                )
                budget_error = abs(signal_rms(perturbation) - target_rms)
                max_budget_error = max(max_budget_error, budget_error)
                if budget_error > 1e-6:
                    errors.append(f"RMS budget mismatch: {out_path}")
                if not close(
                    float(row["attack_perturbation_rms_pre_clip"]), target_rms
                ):
                    errors.append(f"Metadata RMS mismatch: {out_path}")
                if not close(
                    float(row["attack_per_record_scale_factor"]),
                    float(budget["per_record_scale_factor"]),
                ):
                    errors.append(f"Per-record scale mismatch: {out_path}")
                attack = row.get("attack", {})
                if (
                    attack.get("type") != ATTACK_TYPE
                    or attack.get("control_profile") != profile
                ):
                    errors.append(f"Unexpected attack metadata: {out_path}")

                reconstructed = expected_pcm16(clean, perturbation)
                if actual_pcm.shape != reconstructed.shape or not np.array_equal(
                    actual_pcm, reconstructed
                ):
                    errors.append(f"PCM reconstruction mismatch: {out_path}")
                checked_files += 1

    expected_total = int(run_summary.get("total", -1))
    if expected_total != checked_files:
        errors.append(
            f"run_summary total {expected_total} != checked files {checked_files}"
        )
    result = {
        "run_dir": str(run_dir),
        "control_profile": profile,
        "splits": splits,
        "checked_files": checked_files,
        "target_rms_pre_clip": target_rms,
        "template_num_samples": int(template.size),
        "template_duration_s": float(template.size / sample_rate),
        "activity_envelope_nonzero_fraction": float(np.mean(envelope > 0.0)),
        "reference_run": alignment["reference_run"],
        "max_absolute_rms_budget_error": max_budget_error,
        "pcm_reconstruction": "exact_int16",
        "errors": errors,
        "ok": not errors,
    }
    verification_dir = run_dir / "verification"
    verification_dir.mkdir(parents=True, exist_ok=True)
    (verification_dir / "verification_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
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
