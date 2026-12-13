"""Independently verify first-token EOS attack run artifacts."""

from __future__ import annotations

import argparse
import json
import math
import wave
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf


ATTACK_TYPE = "qwen2_5_omni_whitebox_first_token_eos"


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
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


def read_mono(path: Path) -> np.ndarray:
    audio, _ = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return np.asarray(audio, dtype=np.float64)


def recompute_metrics(clean: np.ndarray, adversarial: np.ndarray) -> Dict[str, float]:
    delta = adversarial - clean
    clean_rms = float(np.sqrt(np.mean(clean**2)))
    delta_rms = float(np.sqrt(np.mean(delta**2)))
    if delta_rms == 0.0:
        snr = math.inf
    elif clean_rms == 0.0:
        snr = -math.inf
    else:
        snr = 20.0 * math.log10(clean_rms / delta_rms)
    return {
        "perturbation_rms": delta_rms,
        "perturbation_linf": float(np.max(np.abs(delta))),
        "snr_db_measured_global": snr,
        "clipped_fraction": float(
            np.mean(np.abs(adversarial) >= (32767.0 / 32768.0))
        ),
    }


def close(left: float, right: float, tolerance: float = 1e-7) -> bool:
    if math.isinf(left) or math.isinf(right):
        return left == right
    return abs(left - right) <= tolerance


def verify_run(
    run_dir: Path,
    splits: List[str],
    require_target_success: bool,
) -> Dict[str, Any]:
    config = read_json(run_dir / "config.json")
    run_summary = read_json(run_dir / "run_summary.json")
    epsilon = float(config["epsilon_linf"])
    min_snr_db = config.get("min_snr_db")
    errors: List[str] = []
    checked_files = 0
    target_successes = 0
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
                if not output_path.is_file() or not clean_path.is_file():
                    errors.append(f"Missing clean or adversarial WAV: {output_path}")
                    continue
                output_info = wav_info(output_path)
                clean_info = wav_info(clean_path)
                if output_info["sample_rate"] != clean_info["sample_rate"]:
                    errors.append(f"Sample-rate mismatch: {output_path}")
                if output_info["num_samples"] != clean_info["num_samples"]:
                    errors.append(f"Sample-count mismatch: {output_path}")
                if output_info["channels"] != 1 or output_info["sample_width"] != 2:
                    errors.append(f"Unexpected output WAV format: {output_path}")

                clean = read_mono(clean_path)
                adversarial = read_mono(output_path)
                measured = recompute_metrics(clean, adversarial)
                for key, value in measured.items():
                    recorded = float(row[key])
                    if math.isfinite(recorded) and math.isfinite(value):
                        max_metric_error = max(max_metric_error, abs(recorded - value))
                    if not close(recorded, value):
                        errors.append(
                            f"Metric mismatch {key}: {output_path}; "
                            f"recorded={recorded}, measured={value}"
                        )
                if measured["perturbation_linf"] > epsilon + (1.0 / 32767.0) + 1e-7:
                    errors.append(
                        f"L_inf budget exceeded: {output_path}; "
                        f"{measured['perturbation_linf']} > {epsilon}"
                    )
                if min_snr_db is not None and measured["snr_db_measured_global"] < float(min_snr_db) - 1e-4:
                    errors.append(
                        f"SNR budget violated: {output_path}; "
                        f"{measured['snr_db_measured_global']} < {min_snr_db}"
                    )

                attack = row.get("attack", {})
                if attack.get("type") != ATTACK_TYPE:
                    errors.append(f"Unexpected attack type: {output_path}")
                if attack.get("target_token") != "<|im_end|>":
                    errors.append(f"Unexpected EOS token string: {output_path}")
                target_id = int(attack.get("target_token_id", -1))
                generated_id = attack.get("adversarial_generation", {}).get(
                    "first_token_id"
                )
                graph_success = bool(
                    attack.get("adversarial_first_token", {}).get(
                        "target_is_argmax", False
                    )
                )
                clean_already_target = bool(attack.get("clean_already_target", False))
                expected_success = bool(
                    not clean_already_target
                    and generated_id == target_id
                    and graph_success
                )
                recorded_success = bool(row.get("attack_target_model_success", False))
                if expected_success != recorded_success:
                    errors.append(f"Target-success flag mismatch: {output_path}")
                if recorded_success:
                    target_successes += 1
                elif require_target_success:
                    errors.append(f"Target EOS not achieved: {output_path}")
                checked_files += 1

    if int(run_summary.get("completed", -1)) != checked_files:
        errors.append(
            f"run_summary completed {run_summary.get('completed')} != "
            f"checked files {checked_files}"
        )
    if int(run_summary.get("target_successes", -1)) != target_successes:
        errors.append(
            f"run_summary target_successes {run_summary.get('target_successes')} != "
            f"verified {target_successes}"
        )
    result = {
        "run_dir": str(run_dir),
        "splits": splits,
        "checked_files": checked_files,
        "target_successes": target_successes,
        "target_success_rate": (
            float(target_successes / checked_files) if checked_files else 0.0
        ),
        "require_target_success": require_target_success,
        "max_absolute_metric_error": max_metric_error,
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
    parser.add_argument("--require-target-success", action="store_true")
    args = parser.parse_args()
    result = verify_run(
        args.run_dir.expanduser().resolve(),
        args.splits,
        args.require_target_success,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
