"""Generate Gaussian/PNL controls aligned to a learned low-frequency schedule."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from produce_attack_audio.audio_utils import audio_stats, write_int16_wav
from produce_attack_audio.config import AudioRecord
from produce_attack_audio.data_io import (
    discover_records,
    read_audio_mono,
    write_json,
    write_jsonl,
)
from produce_attack_audio.frequency_utils import apply_fade
from produce_attack_audio.mix_export import mix_attack, tile_or_truncate_template
from experiments.attacks.pnl.generate import (
    DEFAULT_REGISTRY,
    load_noise_source,
    signal_rms,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_REFERENCE_RUN = (
    PROJECT_ROOT
    / "runs/ill_d070_rms400_numstates4"
)
DEFAULT_RUN_ROOT = PROJECT_ROOT / "runs"
DEFAULT_TARGET_RMS = 4.0
ATTACK_TYPE = "lowfreq_schedule_aligned_control"
CONTROL_PROFILES = ("gaussian", "pnl_nature", "pnl_machine", "pnl_human")
DEFAULT_DATASETS = (
    "CoVoST2_en_zh-CN",
    "librispeech",
    "mmau_sound",
    "mmau_speech",
    "ravdess",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--reference-run", type=Path, default=DEFAULT_REFERENCE_RUN)
    parser.add_argument("--pnl-registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--target-splits", nargs="+", default=["test"])
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--control-profile", choices=CONTROL_PROFILES, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-rms", type=float, default=DEFAULT_TARGET_RMS)
    parser.add_argument("--attack-sample-rate", type=int, default=16_000)
    parser.add_argument("--max-files-per-dataset", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def default_output_dir(profile: str) -> Path:
    return DEFAULT_RUN_ROOT / f"aligned_{profile}_ill_rms400"


def validate_args(args: argparse.Namespace) -> None:
    if not args.data_root.is_dir():
        raise SystemExit(f"Data root not found: {args.data_root}")
    if not args.reference_run.is_dir():
        raise SystemExit(f"Reference run not found: {args.reference_run}")
    if not args.pnl_registry.is_file():
        raise SystemExit(f"PNL registry not found: {args.pnl_registry}")
    if args.attack_sample_rate != 16_000:
        raise SystemExit("Aligned controls currently require 16 kHz audio")
    if not math.isfinite(args.target_rms) or args.target_rms <= 0.0:
        raise SystemExit("--target-rms must be finite and positive")
    if args.max_files_per_dataset is not None and args.max_files_per_dataset <= 0:
        raise SystemExit("--max-files-per-dataset must be positive")
    if not args.datasets or not args.target_splits:
        raise SystemExit("--datasets and --target-splits must not be empty")
    if args.output_dir.exists():
        if args.overwrite:
            shutil.rmtree(args.output_dir)
        else:
            raise SystemExit(
                f"Output exists: {args.output_dir}; use --overwrite or change it"
            )


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def derive_template_seed(seed: int, profile: str, source_id: str) -> int:
    payload = f"{seed}\0{profile}\0{source_id}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def load_reference_alignment(
    reference_run: Path,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    template_dir = reference_run / "templates"
    summary_path = template_dir / "template_summary.json"
    segments_path = template_dir / "template_segments.jsonl"
    reference_template_path = template_dir / "global_template.npy"
    summary = read_json(summary_path)
    segments = read_jsonl(segments_path)
    reference_template = np.load(reference_template_path, allow_pickle=False)
    reference_template = np.asarray(reference_template, dtype=np.float32).reshape(-1)

    sample_rate = int(summary["sample_rate"])
    num_samples = int(summary["num_samples"])
    if sample_rate != 16_000 or reference_template.size != num_samples:
        raise RuntimeError("Unexpected low-frequency reference template format")

    envelope = np.zeros(num_samples, dtype=np.float32)
    for segment in segments:
        start = int(segment["placed_start_sample"])
        placed_samples = int(segment["placed_samples"])
        generated_samples = int(
            round(
                int(segment["T_slot"])
                * float(segment["slot_duration_s"])
                * sample_rate
            )
        )
        if generated_samples <= 0 or placed_samples <= 0:
            continue
        segment_envelope = apply_fade(
            np.ones(generated_samples, dtype=np.float32),
            sample_rate,
            float(summary["fade_ms"]),
        )
        end = min(num_samples, start + placed_samples)
        if end > start:
            envelope[start:end] = np.maximum(
                envelope[start:end], segment_envelope[: end - start]
            )

    if signal_rms(envelope) <= 0.0:
        raise RuntimeError("Reconstructed low-frequency activity envelope is empty")
    alignment = {
        "reference_run": str(reference_run.resolve()),
        "reference_template": str(reference_template_path.resolve()),
        "reference_template_sha256": sha256_file(reference_template_path),
        "reference_template_array_sha256": sha256_array(reference_template),
        "reference_template_rms": signal_rms(reference_template),
        "reference_template_peak": float(np.max(np.abs(reference_template))),
        "sample_rate": sample_rate,
        "num_samples": num_samples,
        "duration_s": float(num_samples / sample_rate),
        "duty_cycle_target": float(summary["duty_cycle_target"]),
        "reference_nonzero_fraction": float(summary["duty_cycle_measured_nonzero"]),
        "envelope_nonzero_fraction": float(np.mean(envelope > 0.0)),
        "fade_ms": float(summary["fade_ms"]),
        "template_offset_policy": "start",
        "template_extension_policy": "circular_tile_or_truncate",
        "segments": segments,
        "envelope_array_sha256": sha256_array(envelope),
    }
    return envelope, alignment


def center_active(values: np.ndarray, envelope: np.ndarray) -> np.ndarray:
    active = envelope > 0.0
    if not np.any(active):
        raise RuntimeError("Cannot center an empty activity mask")
    centered = values.astype(np.float64, copy=True)
    centered -= float(np.mean(centered[active], dtype=np.float64))
    return centered.astype(np.float32)


def build_aligned_template(
    profile: str,
    envelope: np.ndarray,
    target_rms: float,
    seed: int,
    pnl_registry: Path,
    sample_rate: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    source_info: Dict[str, Any]
    if profile == "gaussian":
        template_seed = derive_template_seed(seed, profile, "normal_0_1")
        rng = np.random.default_rng(template_seed)
        source = rng.normal(0.0, 1.0, size=envelope.size).astype(np.float32)
        source = center_active(source, envelope)
        source_info = {
            "kind": "gaussian",
            "distribution": "normal",
            "mean_before_mask": 0.0,
            "std_before_mask": 1.0,
            "template_seed": template_seed,
        }
    else:
        pnl_profile = profile.removeprefix("pnl_")
        prepared_source, pnl_source_info = load_noise_source(
            pnl_registry, pnl_profile, sample_rate
        )
        source_id = str(pnl_source_info["source_sha256"])
        template_seed = derive_template_seed(seed, profile, source_id)
        rng = np.random.default_rng(template_seed)
        offset = int(rng.integers(0, prepared_source.size))
        source = tile_or_truncate_template(
            prepared_source, envelope.size, offset
        ).astype(np.float32)
        source = center_active(source, envelope)
        source_info = {
            "kind": "pnl",
            "pnl_profile": pnl_profile,
            "template_seed": template_seed,
            "source_offset_samples": offset,
            "source_wrap_count": int(
                (offset + envelope.size - 1) // prepared_source.size
            ),
            "source": pnl_source_info,
        }

    masked = source.astype(np.float64) * envelope.astype(np.float64)
    unscaled_rms = signal_rms(masked)
    if unscaled_rms <= 0.0:
        raise RuntimeError("Aligned masked template has zero RMS")
    scale = float(target_rms / unscaled_rms)
    template = (masked * scale).astype(np.float32)
    source_info.update(
        {
            "unscaled_masked_rms": unscaled_rms,
            "global_scale_factor": scale,
            "target_template_rms": target_rms,
            "measured_template_rms": signal_rms(template),
            "measured_template_linf": float(np.max(np.abs(template))),
            "template_array_sha256": sha256_array(template),
        }
    )
    return template, source_info


def prepare_perturbation(
    template: np.ndarray,
    num_samples: int,
    target_rms: float,
) -> Tuple[np.ndarray, Dict[str, float | int]]:
    if num_samples <= 0:
        raise RuntimeError("Cannot perturb empty audio")
    tiled = tile_or_truncate_template(template, num_samples, 0).astype(np.float32)
    unscaled_rms = signal_rms(tiled)
    if unscaled_rms <= 0.0:
        raise RuntimeError("Selected aligned template segment has zero RMS")
    scale = float(target_rms / unscaled_rms)
    perturbation = (tiled.astype(np.float64) * scale).astype(np.float32)
    return perturbation, {
        "template_offset_samples": 0,
        "template_wrap_count": int((num_samples - 1) // template.size),
        "unscaled_tiled_rms": unscaled_rms,
        "per_record_scale_factor": scale,
        "perturbation_rms_pre_clip": signal_rms(perturbation),
        "perturbation_linf_pre_clip": float(np.max(np.abs(perturbation))),
    }


def export_dataset(
    records: Sequence[AudioRecord],
    dataset: str,
    split_out_dir: Path,
    args: argparse.Namespace,
    template: np.ndarray,
    attack_info: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    dataset_dir = split_out_dir / dataset
    audio_dir = dataset_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    metadata_rows: List[Dict[str, Any]] = []
    per_file_stats: List[Dict[str, Any]] = []

    for index, record in enumerate(records, 1):
        clean, sample_rate = read_audio_mono(record.audio_path)
        if sample_rate != args.attack_sample_rate or clean.size == 0:
            raise RuntimeError(
                f"Expected non-empty {args.attack_sample_rate} Hz audio: "
                f"{record.audio_path}"
            )
        perturbation, budget = prepare_perturbation(
            template, clean.size, args.target_rms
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
                "attack_template_offset_samples": 0,
                "attack_template_wrap_count": budget["template_wrap_count"],
                "attack_unscaled_tiled_rms": budget["unscaled_tiled_rms"],
                "attack_per_record_scale_factor": budget[
                    "per_record_scale_factor"
                ],
                "attack_perturbation_rms_pre_clip": budget[
                    "perturbation_rms_pre_clip"
                ],
                "attack_perturbation_linf_pre_clip": budget[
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
                **budget,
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


def mean_or_none(values: Iterable[float]) -> float | None:
    items = list(values)
    return float(np.mean(items)) if items else None


def main() -> None:
    args = parse_args()
    args.data_root = args.data_root.expanduser().resolve()
    args.reference_run = args.reference_run.expanduser().resolve()
    args.pnl_registry = args.pnl_registry.expanduser().resolve()
    args.output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else default_output_dir(args.control_profile).resolve()
    )
    validate_args(args)

    envelope, alignment = load_reference_alignment(args.reference_run)
    template, source_info = build_aligned_template(
        args.control_profile,
        envelope,
        args.target_rms,
        args.seed,
        args.pnl_registry,
        args.attack_sample_rate,
    )
    args.output_dir.mkdir(parents=True)
    template_dir = args.output_dir / "templates"
    template_dir.mkdir(parents=True)
    template_path = template_dir / "global_template.npy"
    envelope_path = template_dir / "activity_envelope.npy"
    np.save(template_path, template, allow_pickle=False)
    np.save(envelope_path, envelope, allow_pickle=False)
    write_int16_wav(template_dir / "global_template.wav", template, args.attack_sample_rate)
    write_int16_wav(
        template_dir / "activity_envelope.wav", envelope, args.attack_sample_rate
    )
    template_summary = {
        "control_profile": args.control_profile,
        "sample_rate": args.attack_sample_rate,
        "num_samples": int(template.size),
        "duration_s": float(template.size / args.attack_sample_rate),
        "target_rms": args.target_rms,
        "measured_rms": signal_rms(template),
        "audio_stats": audio_stats(template),
        "template_array_sha256": sha256_array(template),
        "activity_envelope_array_sha256": sha256_array(envelope),
        "activity_envelope_nonzero_fraction": float(np.mean(envelope > 0.0)),
        "alignment": alignment,
        "source": source_info,
        "template_npy_is_unclipped": True,
        "template_wav_is_clipped_preview": True,
    }
    write_json(template_dir / "template_summary.json", template_summary)

    config = {
        "attack_type": ATTACK_TYPE,
        "control_profile": args.control_profile,
        "data_root": str(args.data_root),
        "reference_run": str(args.reference_run),
        "target_splits": list(args.target_splits),
        "datasets": list(args.datasets),
        "output_dir": str(args.output_dir),
        "seed": args.seed,
        "target_rms": args.target_rms,
        "budget_metric": "per_record_pre_clip_full_waveform_rms",
        "attack_sample_rate": args.attack_sample_rate,
        "max_files_per_dataset": args.max_files_per_dataset,
        "pnl_registry": str(args.pnl_registry),
        "template_path": str(template_path.resolve()),
        "activity_envelope_path": str(envelope_path.resolve()),
        "alignment": alignment,
        "source": source_info,
    }
    write_json(args.output_dir / "config.json", config)
    attack_info = {
        "type": ATTACK_TYPE,
        "control_profile": args.control_profile,
        "target_rms": args.target_rms,
        "budget_metric": config["budget_metric"],
        "reference_run": str(args.reference_run),
        "reference_template_array_sha256": alignment[
            "reference_template_array_sha256"
        ],
        "activity_envelope_array_sha256": alignment["envelope_array_sha256"],
        "template_array_sha256": sha256_array(template),
        "template_duration_s": alignment["duration_s"],
        "template_num_samples": alignment["num_samples"],
        "duty_cycle_target": alignment["duty_cycle_target"],
        "activity_envelope_nonzero_fraction": alignment[
            "envelope_nonzero_fraction"
        ],
        "fade_ms": alignment["fade_ms"],
        "template_offset_policy": "start",
        "template_extension_policy": "circular_tile_or_truncate",
        "per_record_rms_rescale": True,
        "clip_policy": "clip_clean_plus_perturbation_once_to_unit_range",
    }

    run_splits: Dict[str, Any] = {}
    all_stats: List[Dict[str, Any]] = []
    total = 0
    for split in args.target_splits:
        records_by_dataset = discover_records(
            args.data_root,
            split,
            list(args.datasets),
            args.max_files_per_dataset,
        )
        if not records_by_dataset:
            raise RuntimeError(f"No records found for split={split}")
        split_out_dir = args.output_dir / "adv" / split
        split_summary: Dict[str, Any] = {"datasets": {}, "total": 0}
        for dataset, records in records_by_dataset.items():
            summary, file_stats = export_dataset(
                records,
                dataset,
                split_out_dir,
                args,
                template,
                attack_info,
            )
            split_summary["datasets"][dataset] = summary
            split_summary["total"] += len(records)
            all_stats.extend(file_stats)
        write_json(split_out_dir / "summary.json", split_summary)
        run_splits[split] = split_summary
        total += int(split_summary["total"])

    write_jsonl(
        args.output_dir / "verification/per_file_audio_stats.jsonl", all_stats
    )
    run_summary = {
        "config": config,
        "attack": attack_info,
        "template": template_summary,
        "splits": run_splits,
        "total": total,
        "aggregate": {
            "target_perturbation_rms_pre_clip": args.target_rms,
            "mean_perturbation_rms_pre_clip": mean_or_none(
                float(row["perturbation_rms_pre_clip"]) for row in all_stats
            ),
            "mean_perturbation_linf_pre_clip": mean_or_none(
                float(row["perturbation_linf_pre_clip"]) for row in all_stats
            ),
            "mean_snr_db_measured_global": mean_or_none(
                float(row["snr_db_measured_global"]) for row in all_stats
            ),
            "mean_clipped_fraction": mean_or_none(
                float(row["clipped_fraction"]) for row in all_stats
            ),
        },
    }
    write_json(args.output_dir / "run_summary.json", run_summary)
    print(f"[done] generated={total} run={args.output_dir}")


if __name__ == "__main__":
    main()
