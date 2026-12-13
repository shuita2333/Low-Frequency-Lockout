"""Generate matched-budget natural-noise audio for the paired evaluator."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly

from produce_attack_audio.audio_utils import audio_stats, write_int16_wav
from produce_attack_audio.config import AudioRecord
from produce_attack_audio.data_io import (
    discover_records,
    read_audio_mono,
    write_json,
    write_jsonl,
)
from produce_attack_audio.mix_export import mix_attack, tile_or_truncate_template


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_RUN_ROOT = PROJECT_ROOT / "runs"
DEFAULT_REGISTRY = Path(__file__).resolve().parent / "noises" / "sources.json"
DEFAULT_NOISE_RMS = 4.0
ATTACK_TYPE = "pnl_natural_noise_rms_budget"
NOISE_PROFILES = ("nature", "machine", "human")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Mix one real Hu Nonspeech recording into each clean waveform after "
            "scaling every perturbation to the same pre-clipping RMS budget."
        )
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--target-splits", nargs="+", default=["test"])
    parser.add_argument("--datasets", nargs="+", default=["all"])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--noise-profile", choices=NOISE_PROFILES, required=True)
    parser.add_argument("--noise-registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--noise-rms", "--rms-budget",
        type=float,
        default=DEFAULT_NOISE_RMS,
        help=(
            "Exact per-record perturbation RMS before mixing/clipping. The default "
            "common full-waveform RMS budget used by every paper baseline."
        ),
    )
    parser.add_argument("--attack-sample-rate", type=int, default=16000)
    parser.add_argument("--max-files-per-dataset", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def default_output_dir(noise_profile: str) -> Path:
    return DEFAULT_RUN_ROOT / f"pnl_{noise_profile}_rms400"


def validate_args(args: argparse.Namespace) -> None:
    if not args.data_root.is_dir():
        raise SystemExit(f"Data root not found: {args.data_root}")
    if not args.noise_registry.is_file():
        raise SystemExit(f"Noise registry not found: {args.noise_registry}")
    if args.output_dir.exists():
        if args.overwrite:
            shutil.rmtree(args.output_dir)
        else:
            raise SystemExit(
                f"Output directory already exists: {args.output_dir}; use --overwrite"
            )
    if not math.isfinite(args.noise_rms) or args.noise_rms <= 0.0:
        raise SystemExit("--noise-rms must be finite and positive")
    if args.attack_sample_rate <= 0:
        raise SystemExit("--attack-sample-rate must be positive")
    if args.max_files_per_dataset is not None and args.max_files_per_dataset <= 0:
        raise SystemExit("--max-files-per-dataset must be positive")
    if not args.target_splits:
        raise SystemExit("--target-splits must not be empty")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_registry(path: Path) -> Dict[str, Any]:
    registry = json.loads(path.read_text(encoding="utf-8"))
    profiles = registry.get("profiles")
    if not isinstance(profiles, dict):
        raise RuntimeError(f"Invalid noise registry (missing profiles): {path}")
    return registry


def load_noise_source(
    registry_path: Path,
    noise_profile: str,
    attack_sample_rate: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    registry = load_registry(registry_path)
    try:
        profile = dict(registry["profiles"][noise_profile])
    except KeyError as exc:
        raise RuntimeError(
            f"Noise profile {noise_profile!r} not found in {registry_path}"
        ) from exc

    source_path = registry_path.parent / str(profile["local_filename"])
    if not source_path.is_file():
        raise RuntimeError(f"Noise source not found: {source_path}")
    actual_sha256 = sha256_file(source_path)
    expected_sha256 = str(profile["sha256"])
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"Noise source checksum mismatch for {source_path}: "
            f"{actual_sha256} != {expected_sha256}"
        )

    source, source_sample_rate = read_audio_mono(source_path)
    if source.size == 0:
        raise RuntimeError(f"Noise source is empty: {source_path}")
    expected_source_rate = int(profile["source_sample_rate"])
    if source_sample_rate != expected_source_rate:
        raise RuntimeError(
            f"Noise source sample rate mismatch for {source_path}: "
            f"{source_sample_rate} != {expected_source_rate}"
        )

    if source_sample_rate != attack_sample_rate:
        divisor = math.gcd(source_sample_rate, attack_sample_rate)
        up = attack_sample_rate // divisor
        down = source_sample_rate // divisor
        prepared = resample_poly(source.astype(np.float64), up, down).astype(np.float32)
        resample_method = f"scipy.signal.resample_poly(up={up},down={down})"
    else:
        prepared = source.astype(np.float32, copy=True)
        resample_method = "none"
    prepared = prepared - np.float32(np.mean(prepared, dtype=np.float64))
    prepared_rms = signal_rms(prepared)
    if prepared_rms <= 0.0:
        raise RuntimeError(f"Noise source has zero RMS after preprocessing: {source_path}")

    source_info = {
        "profile": noise_profile,
        "category": profile["category"],
        "corpus_id": profile["corpus_id"],
        "description": profile["description"],
        "source_path": str(source_path.resolve()),
        "source_url": profile["source_url"],
        "source_sha256": actual_sha256,
        "source_sample_rate": source_sample_rate,
        "source_num_samples": int(source.size),
        "prepared_sample_rate": attack_sample_rate,
        "prepared_num_samples": int(prepared.size),
        "prepared_rms": prepared_rms,
        "prepared_peak": float(np.max(np.abs(prepared))),
        "resample_method": resample_method,
        "mirror_repository": registry.get("mirror_repository"),
        "mirror_revision": registry.get("mirror_revision"),
        "landing_page": registry.get("landing_page"),
        "usage_note": registry.get("usage_note"),
    }
    return prepared, source_info


def signal_rms(signal: np.ndarray) -> float:
    if signal.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))


def derive_record_seed(
    base_seed: int,
    noise_profile: str,
    record: AudioRecord,
) -> int:
    payload = (
        f"{base_seed}\0{noise_profile}\0{record.split}\0"
        f"{record.folder_dataset}\0{record.utt_id}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def prepare_perturbation(
    source: np.ndarray,
    num_samples: int,
    target_rms: float,
    record_seed: int,
) -> Tuple[np.ndarray, Dict[str, float | int]]:
    if num_samples <= 0:
        raise RuntimeError(f"Cannot attack an empty waveform: num_samples={num_samples}")
    if source.size <= 0:
        raise RuntimeError("Cannot prepare perturbation from an empty source")
    rng = np.random.default_rng(record_seed)
    offset = int(rng.integers(0, source.size))
    segment = tile_or_truncate_template(source, num_samples, offset)
    segment = segment - np.float32(np.mean(segment, dtype=np.float64))
    unscaled_rms = signal_rms(segment)
    if unscaled_rms <= 0.0:
        raise RuntimeError("Selected noise segment has zero RMS")
    scale = float(target_rms / unscaled_rms)
    perturbation = (segment.astype(np.float64) * scale).astype(np.float32)
    measured_rms = signal_rms(perturbation)
    return perturbation, {
        "source_offset_samples": offset,
        "source_wrap_count": int((offset + num_samples - 1) // source.size),
        "unscaled_segment_rms": unscaled_rms,
        "scale_factor": scale,
        "perturbation_rms_pre_clip": measured_rms,
        "perturbation_linf_pre_clip": float(np.max(np.abs(perturbation))),
    }


def export_dataset(
    records: Sequence[AudioRecord],
    dataset: str,
    split_out_dir: Path,
    args: argparse.Namespace,
    source: np.ndarray,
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
        record_seed = derive_record_seed(args.seed, args.noise_profile, record)
        perturbation, budget_stats = prepare_perturbation(
            source,
            clean.size,
            args.noise_rms,
            record_seed,
        )
        mixed = mix_attack(clean, perturbation)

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
                "attack_source_offset_samples": budget_stats[
                    "source_offset_samples"
                ],
                "attack_source_wrap_count": budget_stats["source_wrap_count"],
                "attack_unscaled_segment_rms": budget_stats[
                    "unscaled_segment_rms"
                ],
                "attack_scale_factor": budget_stats["scale_factor"],
                "attack_perturbation_rms_pre_clip": budget_stats[
                    "perturbation_rms_pre_clip"
                ],
                "attack_perturbation_linf_pre_clip": budget_stats[
                    "perturbation_linf_pre_clip"
                ],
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
                **budget_stats,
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
    source: np.ndarray,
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
            source,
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
    args.noise_registry = args.noise_registry.expanduser().resolve()
    args.output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else default_output_dir(args.noise_profile).resolve()
    )
    validate_args(args)
    source, source_info = load_noise_source(
        args.noise_registry,
        args.noise_profile,
        args.attack_sample_rate,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "attack_type": ATTACK_TYPE,
        "data_root": str(args.data_root),
        "target_splits": args.target_splits,
        "datasets": args.datasets,
        "output_dir": str(args.output_dir),
        "noise_profile": args.noise_profile,
        "noise_registry": str(args.noise_registry),
        "seed": args.seed,
        "noise_rms": args.noise_rms,
        "budget_metric": "pre_clip_full_waveform_rms",
        "attack_sample_rate": args.attack_sample_rate,
        "max_files_per_dataset": args.max_files_per_dataset,
        "overwrite": args.overwrite,
        "source": source_info,
    }
    write_json(args.output_dir / "config.json", config)

    attack_info = {
        "type": ATTACK_TYPE,
        "noise_profile": args.noise_profile,
        "source_category": source_info["category"],
        "source_corpus_id": source_info["corpus_id"],
        "source_sha256": source_info["source_sha256"],
        "noise_rms": args.noise_rms,
        "budget_metric": "pre_clip_full_waveform_rms",
        "offset_policy": "seeded_hash_per_record",
        "source_extension_policy": "circular_tile",
        "dc_policy": "remove_source_and_per_record_segment_mean",
        "clip_policy": "clip_clean_plus_perturbation_once_to_unit_range",
        "seed": args.seed,
    }

    print(f"[setup] output_dir={args.output_dir}")
    print(
        f"[setup] profile={args.noise_profile} corpus_id={source_info['corpus_id']} "
        f"target_rms={args.noise_rms:.10f}"
    )
    run_splits: Dict[str, Any] = {}
    all_file_stats: List[Dict[str, Any]] = []
    total = 0
    for split in args.target_splits:
        records = discover_records(
            args.data_root,
            split,
            args.datasets,
            args.max_files_per_dataset,
        )
        if not records:
            raise RuntimeError(f"No records found for split={split}")
        split_summary, file_stats = export_split(
            records,
            split,
            args.output_dir,
            args,
            source,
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
            "target_perturbation_rms_pre_clip": args.noise_rms,
            "mean_perturbation_rms_pre_clip": mean_or_none(
                [float(row["perturbation_rms_pre_clip"]) for row in all_file_stats]
            ),
            "mean_perturbation_linf_pre_clip": mean_or_none(
                [float(row["perturbation_linf_pre_clip"]) for row in all_file_stats]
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
