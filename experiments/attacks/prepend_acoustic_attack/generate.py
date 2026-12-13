"""Export all released Whisper EOT prefixes in the paired-evaluation layout."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from produce_attack_audio.audio_utils import audio_stats
from produce_attack_audio.config import DATASET_FOLDERS, AudioRecord
from produce_attack_audio.data_io import discover_records, write_json, write_jsonl

from .pretrained_common import (
    DEFAULT_PREFIX_DIR,
    DEFAULT_RUN_ROOT,
    PROJECT_ROOT,
    PrefixSpec,
    resolve_prefix_specs,
    sha256_file,
    validate_prefix_files,
)


DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepend released universal Whisper EOT attack segments to staged "
            "audio and create one standard run per source Whisper model."
        )
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--target-splits", nargs="+", default=["test"])
    parser.add_argument("--datasets", nargs="+", default=["all"])
    parser.add_argument("--prefixes", nargs="+", default=["all"])
    parser.add_argument("--prefix-dir", type=Path, default=DEFAULT_PREFIX_DIR)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--attack-sample-rate", type=int, default=16000)
    parser.add_argument("--max-files-per-dataset", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_prefix(path: Path) -> np.ndarray:
    prefix = np.load(path, allow_pickle=False)
    if prefix.ndim != 1 or prefix.size == 0:
        raise ValueError(f"Expected a non-empty 1-D prefix at {path}, got {prefix.shape}")
    prefix = np.asarray(prefix, dtype=np.float32)
    if not np.all(np.isfinite(prefix)):
        raise ValueError(f"Prefix contains non-finite values: {path}")
    if float(np.max(np.abs(prefix))) > 1.0:
        raise ValueError(f"Prefix exceeds normalized audio range [-1, 1]: {path}")
    return prefix


def float_prefix_to_pcm16(prefix: np.ndarray) -> np.ndarray:
    """Match the released demo's float-to-WAV conversion policy."""
    scaled = np.clip(prefix, -1.0, 1.0) * 32767.0
    return scaled.astype(np.int16)


def pcm_sha256(samples: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(samples, dtype="<i2").tobytes()).hexdigest()


def read_pcm16_mono(path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        compression = wav_file.getcomptype()
        frames = wav_file.readframes(wav_file.getnframes())
    if channels != 1 or sample_width != 2 or compression != "NONE":
        raise ValueError(
            f"Expected mono PCM16 WAV at {path}; got channels={channels}, "
            f"sample_width={sample_width}, compression={compression}"
        )
    return np.frombuffer(frames, dtype="<i2").copy(), int(sample_rate)


def write_pcm16_mono(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(np.asarray(samples, dtype="<i2").tobytes())


def normalized_pcm(samples: np.ndarray) -> np.ndarray:
    return np.asarray(samples, dtype=np.float32) / 32768.0


def resolve_datasets(args: argparse.Namespace) -> List[str]:
    return list(DATASET_FOLDERS) if args.datasets == ["all"] else list(args.datasets)


def validate_args(args: argparse.Namespace, specs: Sequence[PrefixSpec]) -> None:
    if not args.data_root.is_dir():
        raise SystemExit(f"Data root not found: {args.data_root}")
    if args.attack_sample_rate <= 0:
        raise SystemExit("--attack-sample-rate must be positive")
    if args.max_files_per_dataset is not None and args.max_files_per_dataset <= 0:
        raise SystemExit("--max-files-per-dataset must be positive")
    if not args.target_splits:
        raise SystemExit("--target-splits must not be empty")
    validate_prefix_files(specs, args.prefix_dir)

    existing = [args.run_root / spec.run_id for spec in specs if (args.run_root / spec.run_id).exists()]
    if existing and not args.overwrite:
        rendered = "\n  ".join(str(path) for path in existing)
        raise SystemExit(f"Output run directories already exist; use --overwrite:\n  {rendered}")


def prepare_run_dir(run_dir: Path, overwrite: bool) -> None:
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(run_dir)
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)


def build_attack_info(
    spec: PrefixSpec,
    prefix_path: Path,
    prefix: np.ndarray,
    prefix_pcm: np.ndarray,
    sample_rate: int,
) -> Dict[str, Any]:
    return {
        "type": "universal_pretrained_eot_prepend",
        "placement": "prepend_without_truncation",
        "objective": "maximize_whisper_eot_as_first_generated_token",
        "pretrained": True,
        "source_whisper_model": spec.whisper_model,
        "source_prefix_key": spec.key,
        "source_prefix_file": str(prefix_path.resolve()),
        "source_prefix_sha256": sha256_file(prefix_path),
        "prefix_pcm_sha256": pcm_sha256(prefix_pcm),
        "prefix_num_samples": int(prefix.size),
        "prefix_duration_s": float(prefix.size / sample_rate),
        "prefix_sample_rate": sample_rate,
        "prefix_clip_bound": float(np.max(np.abs(prefix))),
        "prefix_audio_stats_float": audio_stats(prefix),
        "prefix_audio_stats_pcm16": audio_stats(normalized_pcm(prefix_pcm)),
        "prefix_quantization": "clip_unit_multiply_32767_truncate_pcm16",
        "clean_payload_policy": "preserve_original_pcm16_samples_exactly",
        "snr_semantics": "undefined_for_prepend_concatenation",
    }


def export_dataset(
    records: Sequence[AudioRecord],
    dataset: str,
    split_out_dir: Path,
    prefix_pcm: np.ndarray,
    args: argparse.Namespace,
    attack_info: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    dataset_dir = split_out_dir / dataset
    audio_dir = dataset_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    metadata_rows: List[Dict[str, Any]] = []
    per_file_stats: List[Dict[str, Any]] = []

    for record in records:
        clean_pcm, sample_rate = read_pcm16_mono(record.audio_path)
        if sample_rate != args.attack_sample_rate:
            raise RuntimeError(
                f"Sample-rate mismatch for {record.audio_path}: "
                f"{sample_rate} != {args.attack_sample_rate}"
            )
        adversarial_pcm = np.concatenate((prefix_pcm, clean_pcm))
        out_name = f"{record.utt_id}.wav"
        out_path = audio_dir / out_name
        write_pcm16_mono(out_path, adversarial_pcm, sample_rate)

        clean_num_samples = int(clean_pcm.size)
        prefix_num_samples = int(prefix_pcm.size)
        output_num_samples = int(adversarial_pcm.size)
        clean_stats = audio_stats(normalized_pcm(clean_pcm))
        prefix_stats = audio_stats(normalized_pcm(prefix_pcm))
        adversarial_stats = audio_stats(normalized_pcm(adversarial_pcm))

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
                "num_samples": output_num_samples,
                "duration_s": float(output_num_samples / sample_rate),
                "clean_num_samples": clean_num_samples,
                "clean_duration_s": float(clean_num_samples / sample_rate),
                "attack": attack_info,
                "attack_prefix_num_samples": prefix_num_samples,
                "attack_prefix_duration_s": float(prefix_num_samples / sample_rate),
                "attack_clean_start_sample": prefix_num_samples,
                "attack_clean_start_s": float(prefix_num_samples / sample_rate),
                "attack_output_num_samples": output_num_samples,
                "snr_db_measured_global": None,
                "snr_db_measured_active": None,
                "clipped_fraction": 0.0,
                "audio_stats_clean": clean_stats,
                "audio_stats_prefix": prefix_stats,
                "audio_stats_adversarial": adversarial_stats,
            }
        )
        metadata_rows.append(row)
        per_file_stats.append(
            {
                "split": record.split,
                "dataset": dataset,
                "utt_id": record.utt_id,
                "clean_path": str(record.audio_path.resolve()),
                "output_path": str(out_path),
                "sample_rate": sample_rate,
                "clean_num_samples": clean_num_samples,
                "prefix_num_samples": prefix_num_samples,
                "output_num_samples": output_num_samples,
                "clean_payload_sha256": pcm_sha256(clean_pcm),
                "output_clean_payload_sha256": pcm_sha256(adversarial_pcm[prefix_num_samples:]),
                "prefix_pcm_sha256": pcm_sha256(adversarial_pcm[:prefix_num_samples]),
                "clipped_fraction": 0.0,
            }
        )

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


def export_run(
    spec: PrefixSpec,
    args: argparse.Namespace,
    datasets: Sequence[str],
) -> Dict[str, Any]:
    prefix_path = spec.path(args.prefix_dir)
    prefix = load_prefix(prefix_path)
    prefix_pcm = float_prefix_to_pcm16(prefix)
    run_dir = args.run_root / spec.run_id
    prepare_run_dir(run_dir, args.overwrite)
    attack_info = build_attack_info(
        spec, prefix_path, prefix, prefix_pcm, args.attack_sample_rate
    )
    config = {
        "attack_type": attack_info["type"],
        "data_root": str(args.data_root),
        "target_splits": list(args.target_splits),
        "datasets": list(datasets),
        "output_dir": str(run_dir),
        "prefix_dir": str(args.prefix_dir),
        "prefix_key": spec.key,
        "prefix_file": str(prefix_path),
        "source_whisper_model": spec.whisper_model,
        "attack_sample_rate": args.attack_sample_rate,
        "max_files_per_dataset": args.max_files_per_dataset,
        "overwrite": args.overwrite,
    }
    write_json(run_dir / "config.json", config)

    run_splits: Dict[str, Any] = {}
    all_file_stats: List[Dict[str, Any]] = []
    total = 0
    for split in args.target_splits:
        records_by_dataset = discover_records(
            args.data_root,
            split,
            list(datasets),
            args.max_files_per_dataset,
        )
        if not records_by_dataset:
            raise RuntimeError(f"No records found for split={split}")
        split_summary: Dict[str, Any] = {"datasets": {}, "total": 0}
        for dataset, records in records_by_dataset.items():
            dataset_summary, file_stats = export_dataset(
                records,
                dataset,
                run_dir / "adv" / split,
                prefix_pcm,
                args,
                attack_info,
            )
            split_summary["datasets"][dataset] = dataset_summary
            split_summary["total"] += len(records)
            all_file_stats.extend(file_stats)
            print(
                f"[{spec.key}][{split}][{dataset}] generated={len(records)}"
            )
        write_json(run_dir / "adv" / split / "summary.json", split_summary)
        run_splits[split] = split_summary
        total += int(split_summary["total"])

    write_jsonl(
        run_dir / "verification" / "per_file_audio_stats.jsonl",
        all_file_stats,
    )
    run_summary = {
        "config": config,
        "attack": attack_info,
        "splits": run_splits,
        "total": total,
        "aggregate": {
            "prefix_num_samples": int(prefix_pcm.size),
            "prefix_duration_s": float(prefix_pcm.size / args.attack_sample_rate),
            "clean_payloads_preserved": True,
            "snr_db_measured_global": None,
            "mean_clipped_fraction": 0.0,
        },
    }
    write_json(run_dir / "run_summary.json", run_summary)
    print(f"[done:{spec.key}] generated={total} run_dir={run_dir}")
    return run_summary


def main() -> None:
    args = parse_args()
    args.data_root = args.data_root.expanduser().resolve()
    args.prefix_dir = args.prefix_dir.expanduser().resolve()
    args.run_root = args.run_root.expanduser().resolve()
    try:
        specs = resolve_prefix_specs(args.prefixes)
        validate_args(args, specs)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
    datasets = resolve_datasets(args)
    args.run_root.mkdir(parents=True, exist_ok=True)

    print(f"[setup] data_root={args.data_root}")
    print(f"[setup] run_root={args.run_root}")
    print(f"[setup] prefixes={[spec.key for spec in specs]}")
    print(f"[setup] datasets={datasets} splits={args.target_splits}")
    for spec in specs:
        export_run(spec, args, datasets)


if __name__ == "__main__":
    main()
