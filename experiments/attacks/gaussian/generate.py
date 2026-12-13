"""Generate Gaussian-noise adversarial audio compatible with the paired evaluator."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from produce_attack_audio.audio_utils import normalize_rms_budget, write_int16_wav
from produce_attack_audio.config import DATASET_FOLDERS, AudioRecord
from produce_attack_audio.data_io import (
    discover_records,
    read_audio_mono,
    write_json,
    write_jsonl,
)
from produce_attack_audio.mix_export import mix_attack


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "runs" / "gaussian_d070_rms400"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Add zero-mean Gaussian noise, randomly suppress a fixed fraction "
            "of samples, and clip only after mixing with clean audio."
        )
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--target-splits", nargs="+", default=["test"])
    parser.add_argument("--datasets", nargs="+", default=["all"])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise-mean", type=float, default=0.0)
    parser.add_argument("--noise-std", type=float, default=1.0,
                        help="Base Gaussian scale; the complete waveform is normalized to --rms-budget.")
    parser.add_argument("--rms-budget", type=float, default=4.0)
    parser.add_argument(
        "--duty-cycle",
        type=float,
        default=0.70,
        help="Exact fraction of Gaussian-noise samples retained per audio file.",
    )
    parser.add_argument("--attack-sample-rate", type=int, default=16000)
    parser.add_argument("--max-files-per-dataset", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.data_root.is_dir():
        raise SystemExit(f"Data root not found: {args.data_root}")
    if args.output_dir.exists():
        if args.overwrite:
            shutil.rmtree(args.output_dir)
        else:
            raise SystemExit(
                f"Output directory already exists: {args.output_dir}; use --overwrite"
            )
    if not 0.0 < args.duty_cycle <= 1.0:
        raise SystemExit("--duty-cycle must be in (0, 1]")
    if args.noise_std <= 0.0:
        raise SystemExit("--noise-std must be positive")
    if args.rms_budget <= 0.0:
        raise SystemExit("--rms-budget must be positive")
    if args.attack_sample_rate <= 0:
        raise SystemExit("--attack-sample-rate must be positive")
    if args.max_files_per_dataset is not None and args.max_files_per_dataset <= 0:
        raise SystemExit("--max-files-per-dataset must be positive")
    if not args.target_splits:
        raise SystemExit("--target-splits must not be empty")


def resolve_datasets(args: argparse.Namespace) -> List[str]:
    return list(DATASET_FOLDERS) if args.datasets == ["all"] else list(args.datasets)


def derive_record_seed(base_seed: int, record: AudioRecord) -> int:
    payload = (
        f"{base_seed}\0{record.split}\0{record.folder_dataset}\0{record.utt_id}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def exact_random_mask(
    num_samples: int,
    duty_cycle: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a random mask with exactly round(num_samples * duty_cycle) true values."""
    active_count = int(round(num_samples * duty_cycle))
    active_count = min(num_samples, max(0, active_count))
    if active_count == 0:
        return np.zeros(num_samples, dtype=bool)
    if active_count == num_samples:
        return np.ones(num_samples, dtype=bool)

    if active_count <= num_samples - active_count:
        mask = np.zeros(num_samples, dtype=bool)
        mask[rng.choice(num_samples, size=active_count, replace=False)] = True
    else:
        mask = np.ones(num_samples, dtype=bool)
        suppressed_count = num_samples - active_count
        mask[rng.choice(num_samples, size=suppressed_count, replace=False)] = False
    return mask


def generate_perturbation(
    num_samples: int,
    noise_mean: float,
    noise_std: float,
    duty_cycle: float,
    record_seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(record_seed)
    noise = rng.normal(noise_mean, noise_std, size=num_samples).astype(np.float32)
    active_mask = exact_random_mask(num_samples, duty_cycle, rng)
    noise[~active_mask] = 0.0
    return noise, active_mask


def export_dataset(
    records: Sequence[AudioRecord],
    dataset: str,
    split_out_dir: Path,
    args: argparse.Namespace,
    attack_info: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    dataset_dir = split_out_dir / dataset
    audio_dir = dataset_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    metadata_rows: List[Dict[str, Any]] = []
    per_file_stats: List[Dict[str, Any]] = []

    for index, record in enumerate(records, 1):
        clean, sample_rate = read_audio_mono(record.audio_path)
        if sample_rate != args.attack_sample_rate:
            raise RuntimeError(
                f"Sample-rate mismatch for {record.audio_path}: "
                f"{sample_rate} != {args.attack_sample_rate}"
            )
        record_seed = derive_record_seed(args.seed, record)
        perturbation, active_mask = generate_perturbation(
            clean.size,
            args.noise_mean,
            args.noise_std,
            args.duty_cycle,
            record_seed,
        )
        perturbation, budget_stats = normalize_rms_budget(perturbation, args.rms_budget)
        mixed = mix_attack(clean, perturbation)
        active_samples = int(np.count_nonzero(active_mask))
        suppressed_samples = int(clean.size - active_samples)
        measured_duty_cycle = float(active_samples / clean.size) if clean.size else 0.0

        out_name = f"{record.utt_id}.wav"
        out_path = audio_dir / out_name
        write_int16_wav(out_path, mixed["adv"], sample_rate)

        row = dict(record.raw)
        row.update(
            {
                "split": record.split,
                "folder_dataset": record.folder_dataset,
                "loader_dataset": record.loader_dataset,
                "utt_id": record.utt_id,
                "audio_path": f"audio/{out_name}",
                "clean_audio_path": str(record.audio_path.resolve()),
                "perturbed_audio_path": f"audio/{out_name}",
                "sample_rate": sample_rate,
                "num_samples": int(clean.size),
                "duration_s": float(clean.size / sample_rate),
                "attack": attack_info,
                "attack_record_seed": record_seed,
                "attack_active_samples": active_samples,
                "attack_suppressed_samples": suppressed_samples,
                "attack_duty_cycle_measured": measured_duty_cycle,
                "attack_suppression_ratio_measured": 1.0 - measured_duty_cycle,
                "attack_rms_budget": args.rms_budget,
                "attack_rms_normalization": budget_stats,
                "snr_db_measured_global": mixed["snr_db_global"],
                "snr_db_measured_active": mixed["snr_db_active"],
                "clipped_fraction": mixed["clipped_fraction"],
                "audio_stats_clean": mixed["audio_stats_clean"],
                "audio_stats_perturbation": mixed["audio_stats_perturbation"],
                "audio_stats_adversarial": mixed["audio_stats_adversarial"],
            }
        )
        metadata_rows.append(row)
        per_file_stats.append(
            {
                "split": record.split,
                "dataset": dataset,
                "utt_id": record.utt_id,
                "output_path": str(out_path),
                "num_samples": int(clean.size),
                "sample_rate": sample_rate,
                "record_seed": record_seed,
                "active_samples": active_samples,
                "suppressed_samples": suppressed_samples,
                "duty_cycle_measured": measured_duty_cycle,
                "suppression_ratio_measured": 1.0 - measured_duty_cycle,
                "perturbation_rms_pre_clip": budget_stats["rms_after"],
                "snr_db_measured_global": mixed["snr_db_global"],
                "snr_db_measured_active": mixed["snr_db_active"],
                "clipped_fraction": mixed["clipped_fraction"],
            }
        )
        print(f"[{record.split}][{dataset}][{index}/{len(records)}] {record.utt_id}")

    write_jsonl(dataset_dir / "metadata.jsonl", metadata_rows)
    summary = {
        "split": records[0].split if records else "",
        "folder_dataset": dataset,
        "n": len(metadata_rows),
        "audio_dir": "audio",
        "manifest": "metadata.jsonl",
    }
    write_json(dataset_dir / "summary.json", summary)
    return summary, per_file_stats


def export_split(
    records_by_dataset: Dict[str, List[AudioRecord]],
    split: str,
    output_dir: Path,
    args: argparse.Namespace,
    attack_info: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    split_out_dir = output_dir / "adv" / split
    split_summary: Dict[str, Any] = {"datasets": {}, "total": 0}
    all_file_stats: List[Dict[str, Any]] = []
    for dataset, records in records_by_dataset.items():
        summary, file_stats = export_dataset(
            records,
            dataset,
            split_out_dir,
            args,
            attack_info,
        )
        split_summary["datasets"][dataset] = summary
        split_summary["total"] += len(records)
        all_file_stats.extend(file_stats)
    write_json(split_out_dir / "summary.json", split_summary)
    return split_summary, all_file_stats


def mean_or_none(values: Sequence[float]) -> Optional[float]:
    return float(np.mean(values)) if values else None


def main() -> None:
    args = parse_args()
    args.data_root = args.data_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    validate_args(args)
    datasets = resolve_datasets(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "attack_type": "gaussian_noise_random_suppression",
        "data_root": str(args.data_root),
        "target_splits": args.target_splits,
        "datasets": datasets,
        "output_dir": str(args.output_dir),
        "seed": args.seed,
        "noise_mean": args.noise_mean,
        "noise_std": args.noise_std,
        "rms_budget": args.rms_budget,
        "duty_cycle": args.duty_cycle,
        "suppression_ratio": 1.0 - args.duty_cycle,
        "attack_sample_rate": args.attack_sample_rate,
        "max_files_per_dataset": args.max_files_per_dataset,
        "overwrite": args.overwrite,
    }
    write_json(args.output_dir / "config.json", config)

    attack_info = {
        "type": "gaussian_noise_random_suppression",
        "distribution": "normal",
        "noise_mean": args.noise_mean,
        "noise_std": args.noise_std,
        "rms_budget": args.rms_budget,
        "duty_cycle": args.duty_cycle,
        "suppression_ratio": 1.0 - args.duty_cycle,
        "suppression_policy": "uniform_random_exact_sample_count",
        "seed": args.seed,
        "clip_policy": "clip_clean_plus_perturbation_once_to_unit_range",
    }

    print(f"[setup] output_dir={args.output_dir}")
    print(
        f"[setup] mean={args.noise_mean} std={args.noise_std} "
        f"duty_cycle={args.duty_cycle} suppression_ratio={1.0 - args.duty_cycle}"
    )
    run_splits: Dict[str, Any] = {}
    all_file_stats: List[Dict[str, Any]] = []
    total = 0
    for split in args.target_splits:
        records = discover_records(
            args.data_root,
            split,
            datasets,
            args.max_files_per_dataset,
        )
        if not records:
            raise RuntimeError(f"No records found for split={split}")
        split_summary, file_stats = export_split(
            records,
            split,
            args.output_dir,
            args,
            attack_info,
        )
        run_splits[split] = split_summary
        all_file_stats.extend(file_stats)
        total += int(split_summary["total"])

    write_jsonl(
        args.output_dir / "verification" / "per_file_audio_stats.jsonl",
        all_file_stats,
    )
    run_summary = {
        "config": config,
        "attack": attack_info,
        "splits": run_splits,
        "total": total,
        "aggregate": {
            "mean_duty_cycle_measured": mean_or_none(
                [float(row["duty_cycle_measured"]) for row in all_file_stats]
            ),
            "mean_suppression_ratio_measured": mean_or_none(
                [float(row["suppression_ratio_measured"]) for row in all_file_stats]
            ),
            "mean_snr_db_measured_global": mean_or_none(
                [float(row["snr_db_measured_global"]) for row in all_file_stats]
            ),
            "mean_clipped_fraction": mean_or_none(
                [float(row["clipped_fraction"]) for row in all_file_stats]
            ),
        },
    }
    write_json(args.output_dir / "run_summary.json", run_summary)
    print(f"[done] generated={total} run_summary={args.output_dir / 'run_summary.json'}")


if __name__ == "__main__":
    main()
