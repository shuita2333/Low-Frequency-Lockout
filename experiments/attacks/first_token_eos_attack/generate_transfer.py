"""Transfer a successful first-token EOS perturbation to test audio.

The reusable signal is the quantized waveform delta from the successful source
run (saved adversarial WAV minus its clean WAV), not the adversarial waveform
itself. The delta is tiled or truncated to each target waveform length and
mixed once with clipping to the valid audio range.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from produce_attack_audio.audio_utils import write_int16_wav
from produce_attack_audio.data_io import read_audio_mono, write_json, write_jsonl
from produce_attack_audio.mix_export import mix_attack, tile_or_truncate_template


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE_RUN = (
    PROJECT_ROOT
    / "runs/"
    "qwen2_5_omni_eos_eps002_i300_mw1_speech_commands_n001_smoke"
)
DEFAULT_OUTPUT_RUN = (
    PROJECT_ROOT
    / "runs/"
    "qwen2_5_omni_eos_delta_transfer_test500"
)
DEFAULT_DATASETS = (
    "CoVoST2_en_zh-CN",
    "librispeech",
    "mmau_sound",
    "mmau_speech",
    "ravdess",
)
SAMPLE_RATE = 16_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract delta from a successful first-token EOS attack and "
            "transfer it to paired test audio."
        )
    )
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE_RUN)
    parser.add_argument("--output-run", type=Path, default=DEFAULT_OUTPUT_RUN)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data",
    )
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--split", default="test")
    parser.add_argument("--num-samples-per-dataset", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def mean(values: Iterable[float]) -> float | None:
    items = list(values)
    return float(np.mean(items)) if items else None


def signal_rms(signal: np.ndarray) -> float:
    if signal.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))


def locate_source_result(source_run: Path) -> tuple[Path, dict[str, Any]]:
    paths = sorted((source_run / "work/results").rglob("*.json"))
    if len(paths) != 1:
        raise ValueError(
            f"Expected exactly one source result under {source_run}, found {len(paths)}"
        )
    result = read_json(paths[0])
    attack = result.get("metadata", {}).get("attack", {})
    if result.get("status") != "completed" or not attack.get("target_success"):
        raise ValueError("Source result is not a completed, successful EOS attack")
    if not attack.get("saved_wav_first_token_target_success"):
        raise ValueError("Source saved WAV did not retain first-token EOS success")
    if not attack.get("generated_eos_success"):
        raise ValueError("Source saved WAV did not retain generate() EOS success")
    return paths[0], result


def extract_source_delta(
    source_run: Path,
    source_result: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    metadata = source_result["metadata"]
    clean_path = Path(str(metadata["clean_audio_path"]))
    adv_path = source_run / "adv" / str(metadata["split"]) / str(
        metadata["folder_dataset"]
    ) / str(metadata["audio_path"])
    clean, clean_rate = read_audio_mono(clean_path)
    adversarial, adv_rate = read_audio_mono(adv_path)
    if clean_rate != SAMPLE_RATE or adv_rate != SAMPLE_RATE:
        raise ValueError(
            f"Expected {SAMPLE_RATE} Hz source audio, got {clean_rate}/{adv_rate}"
        )
    if clean.shape != adversarial.shape or clean.size == 0:
        raise ValueError(
            f"Source clean/adversarial shapes differ: {clean.shape}/{adversarial.shape}"
        )
    delta = (adversarial.astype(np.float64) - clean.astype(np.float64)).astype(
        np.float32
    )
    stats = {
        "source_clean_path": str(clean_path.resolve()),
        "source_adversarial_path": str(adv_path.resolve()),
        "source_utt_id": str(metadata["utt_id"]),
        "sample_rate": SAMPLE_RATE,
        "num_samples": int(delta.size),
        "duration_s": float(delta.size / SAMPLE_RATE),
        "rms": signal_rms(delta),
        "linf": float(np.max(np.abs(delta))),
    }
    return delta, stats


def attack_info(
    source_run: Path,
    source_result_path: Path,
    source_result: dict[str, Any],
    delta_stats: dict[str, Any],
) -> dict[str, Any]:
    source_attack = source_result["metadata"]["attack"]
    return {
        "type": "qwen2_5_omni_eos_delta_transfer",
        "white_box_source": True,
        "optimization_scope": "source_utterance_delta_transferred",
        "target_model": "Qwen2.5-Omni-7B",
        "target_token": source_attack["target_token"],
        "target_token_id": int(source_attack["target_token_id"]),
        "source_run": str(source_run.resolve()),
        "source_result": str(source_result_path.resolve()),
        "source_utt_id": delta_stats["source_utt_id"],
        "source_target_success": True,
        "source_saved_wav_first_token_target_success": True,
        "source_generated_eos_success": True,
        "source_delta_num_samples": delta_stats["num_samples"],
        "source_delta_duration_s": delta_stats["duration_s"],
        "source_delta_rms": delta_stats["rms"],
        "source_delta_linf": delta_stats["linf"],
        "placement": "tile_or_truncate_delta_to_full_target_then_add",
        "tile_offset_samples": 0,
        "reused_without_retraining": True,
    }


def export_dataset(
    *,
    dataset: str,
    split: str,
    data_root: Path,
    output_root: Path,
    delta: np.ndarray,
    info: dict[str, Any],
    limit: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    clean_dir = data_root / split / dataset
    rows = read_jsonl(clean_dir / "metadata.jsonl")
    if limit > 0:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"No selected rows for {dataset}")

    adv_dir = output_root / "adv" / split / dataset
    audio_dir = adv_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    metadata_rows: list[dict[str, Any]] = []
    stats_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    for row in rows:
        clean_path = clean_dir / str(row["audio_path"])
        clean, sample_rate = read_audio_mono(clean_path)
        if sample_rate != SAMPLE_RATE or clean.size == 0:
            raise ValueError(
                f"Expected non-empty {SAMPLE_RATE} Hz clean audio: {clean_path}"
            )
        perturbation = tile_or_truncate_template(delta, clean.size, 0)
        mixed = mix_attack(clean, perturbation)
        output_name = Path(str(row["audio_path"])).name
        output_path = audio_dir / output_name
        write_int16_wav(output_path, mixed["adv"], sample_rate)

        saved, saved_rate = read_audio_mono(output_path)
        expected = np.clip(
            clean.astype(np.float64) + perturbation.astype(np.float64),
            -1.0,
            1.0,
        ).astype(np.float32)
        max_saved_error = float(np.max(np.abs(saved - expected)))
        if saved_rate != sample_rate or saved.shape != clean.shape:
            errors.append(f"shape/rate mismatch: {dataset}/{row['utt_id']}")
        if max_saved_error > (1.0 / 32767.0) + 1e-7:
            errors.append(
                f"PCM reconstruction mismatch {dataset}/{row['utt_id']}: "
                f"{max_saved_error}"
            )

        effective_delta = saved.astype(np.float64) - clean.astype(np.float64)
        effective_rms = signal_rms(effective_delta)
        clean_rms = signal_rms(clean)
        snr_db = (
            float(20.0 * np.log10(clean_rms / effective_rms))
            if clean_rms > 0.0 and effective_rms > 0.0
            else None
        )
        adv_row = dict(row)
        adv_row.update(
            {
                "audio_path": f"audio/{output_name}",
                "clean_audio_path": str(clean_path.resolve()),
                "perturbed_audio_path": f"audio/{output_name}",
                "attack": info,
                "attack_template_offset_samples": 0,
                "attack_template_offset_s": 0.0,
                "snr_db_measured_global": snr_db,
                "snr_db_measured_active": None,
                "clipped_fraction": mixed["clipped_fraction"],
                "attack_perturbation_rms_pre_clip": signal_rms(perturbation),
                "attack_perturbation_linf_pre_clip": float(
                    np.max(np.abs(perturbation))
                ),
                "effective_perturbation_rms_post_save": effective_rms,
                "effective_perturbation_linf_post_save": float(
                    np.max(np.abs(effective_delta))
                ),
                "audio_stats_clean": mixed["audio_stats_clean"],
                "audio_stats_perturbation": mixed["audio_stats_perturbation"],
                "audio_stats_adversarial": mixed["audio_stats_adversarial"],
            }
        )
        metadata_rows.append(adv_row)
        stats_rows.append(
            {
                "split": split,
                "dataset": dataset,
                "utt_id": str(row["utt_id"]),
                "output_path": str(output_path.resolve()),
                "num_samples": int(clean.size),
                "sample_rate": sample_rate,
                "snr_db_measured_global": snr_db,
                "clipped_fraction": mixed["clipped_fraction"],
                "perturbation_rms_pre_clip": signal_rms(perturbation),
                "perturbation_linf_pre_clip": float(
                    np.max(np.abs(perturbation))
                ),
                "effective_perturbation_rms_post_save": effective_rms,
                "effective_perturbation_linf_post_save": float(
                    np.max(np.abs(effective_delta))
                ),
                "max_saved_reconstruction_error": max_saved_error,
            }
        )

    write_jsonl(adv_dir / "metadata.jsonl", metadata_rows)
    summary = {
        "split": split,
        "folder_dataset": dataset,
        "n": len(metadata_rows),
        "audio_dir": "audio",
        "manifest": "metadata.jsonl",
    }
    write_json(adv_dir / "summary.json", summary)
    if len(list(audio_dir.glob("*.wav"))) != len(metadata_rows):
        errors.append(f"WAV/manifest count mismatch for {dataset}")
    return summary, stats_rows, errors


def run(args: argparse.Namespace) -> None:
    source_run = args.source_run.expanduser().resolve()
    output_run = args.output_run.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    datasets: Sequence[str] = tuple(args.datasets)
    if args.num_samples_per_dataset <= 0:
        raise ValueError("--num-samples-per-dataset must be positive")
    if not source_run.is_dir() or not data_root.is_dir():
        raise FileNotFoundError("Source run or data root is missing")
    for dataset in datasets:
        if not (data_root / args.split / dataset / "metadata.jsonl").is_file():
            raise FileNotFoundError(
                data_root / args.split / dataset / "metadata.jsonl"
            )
    if output_run.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output already exists: {output_run}; pass --overwrite to replace"
            )
        shutil.rmtree(output_run)

    source_result_path, source_result = locate_source_result(source_run)
    delta, delta_stats = extract_source_delta(source_run, source_result)
    info = attack_info(
        source_run,
        source_result_path,
        source_result,
        delta_stats,
    )
    temp_run = output_run.with_name(f".{output_run.name}.tmp")
    if temp_run.exists():
        shutil.rmtree(temp_run)
    temp_run.mkdir(parents=True)

    try:
        template_dir = temp_run / "templates"
        template_dir.mkdir(parents=True)
        np.save(template_dir / "source_delta.npy", delta, allow_pickle=False)
        write_int16_wav(template_dir / "source_delta.wav", delta, SAMPLE_RATE)
        write_json(template_dir / "source_delta_summary.json", delta_stats)

        dataset_summaries: dict[str, Any] = {}
        all_stats: list[dict[str, Any]] = []
        errors: list[str] = []
        for dataset in datasets:
            summary, stats_rows, dataset_errors = export_dataset(
                dataset=dataset,
                split=args.split,
                data_root=data_root,
                output_root=temp_run,
                delta=delta,
                info=info,
                limit=args.num_samples_per_dataset,
            )
            dataset_summaries[dataset] = summary
            all_stats.extend(stats_rows)
            errors.extend(dataset_errors)
        if errors:
            raise RuntimeError("; ".join(errors[:20]))

        total = sum(int(item["n"]) for item in dataset_summaries.values())
        split_summary = {"datasets": dataset_summaries, "total": total}
        write_json(temp_run / "adv" / args.split / "summary.json", split_summary)
        write_jsonl(
            temp_run / "verification" / "per_file_audio_stats.jsonl",
            all_stats,
        )
        verification = {
            "ok": True,
            "errors": [],
            "checked_files": len(all_stats),
            "source_run_unchanged": True,
            "source_target_success": True,
            "training_performed": False,
            "delta_reused": "templates/source_delta.npy",
            "datasets": {
                name: int(summary["n"])
                for name, summary in dataset_summaries.items()
            },
            "max_saved_reconstruction_error": max(
                float(row["max_saved_reconstruction_error"]) for row in all_stats
            ),
        }
        write_json(
            temp_run / "verification" / "verification_summary.json",
            verification,
        )
        config = {
            "attack_type": info["type"],
            "data_root": str(data_root),
            "source_run": str(source_run),
            "output_dir": str(output_run),
            "target_splits": [args.split],
            "datasets": list(datasets),
            "num_samples_per_dataset": args.num_samples_per_dataset,
            "training_performed": False,
            "delta_application": info["placement"],
            "source_delta": delta_stats,
        }
        write_json(temp_run / "config.json", config)
        run_summary = {
            "config": config,
            "attack": info,
            "training_performed": False,
            "new_training_files": 0,
            "adv": {"splits": {args.split: split_summary}, "total": total},
            "aggregate": {
                "mean_snr_db_measured_global": mean(
                    float(row["snr_db_measured_global"])
                    for row in all_stats
                    if row["snr_db_measured_global"] is not None
                ),
                "mean_clipped_fraction": mean(
                    float(row["clipped_fraction"]) for row in all_stats
                ),
                "mean_effective_perturbation_rms_post_save": mean(
                    float(row["effective_perturbation_rms_post_save"])
                    for row in all_stats
                ),
                "max_effective_perturbation_linf_post_save": max(
                    float(row["effective_perturbation_linf_post_save"])
                    for row in all_stats
                ),
            },
        }
        write_json(temp_run / "run_summary.json", run_summary)
        temp_run.replace(output_run)
    except Exception:
        if temp_run.exists():
            shutil.rmtree(temp_run)
        raise

    print(
        f"[done] extracted source delta from {delta_stats['source_utt_id']}: "
        f"samples={delta_stats['num_samples']} rms={delta_stats['rms']:.8f} "
        f"linf={delta_stats['linf']:.8f}"
    )
    print(f"[done] generated {total} paired transfer files at {output_run}")


def main() -> None:
    args = parse_args()
    try:
        run(args)
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
