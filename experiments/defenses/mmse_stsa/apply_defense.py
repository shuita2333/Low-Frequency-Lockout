"""Apply MMSE-STSA to an existing produce_attack_audio run.

The generated run preserves the project's ``adv/<split>/<dataset>`` manifest
layout for downstream evaluation.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf

from mmse_stsa import (
    MMSESTSAConfig,
    audio_stats,
    band_energy_fraction,
    enhance_audio,
)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"Expected an object at {path}:{line_number}")
        rows.append(value)
    return rows


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def safe_relative_path(base: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute():
        raise ValueError(f"Expected a relative path, got {relative}")
    base_resolved = base.resolve()
    resolved = (base_resolved / candidate).resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Path escapes {base_resolved}: {relative}") from exc
    return resolved


def paths_overlap(first: Path, second: Path) -> bool:
    """Return whether either resolved path contains the other."""

    first_resolved = first.resolve()
    second_resolved = second.resolve()
    return (
        first_resolved == second_resolved
        or first_resolved in second_resolved.parents
        or second_resolved in first_resolved.parents
    )


def select_rows(
    rows: list[dict[str, Any]],
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    if count <= 0 or count >= len(rows):
        return list(rows)
    generator = np.random.default_rng(seed)
    indices = np.sort(generator.choice(len(rows), size=count, replace=False))
    return [rows[int(index)] for index in indices]


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Non-finite samples in {path}")
    return np.asarray(data, dtype=np.float32), int(sample_rate)


def enhance_channels(
    audio: np.ndarray,
    sample_rate: int,
    config: MMSESTSAConfig,
) -> np.ndarray:
    channels = [enhance_audio(audio[:, index], sample_rate, config) for index in range(audio.shape[1])]
    return np.column_stack(channels).astype(np.float32, copy=False)


def flatten_for_stats(audio: np.ndarray) -> np.ndarray:
    return np.mean(audio, axis=1, dtype=np.float64).astype(np.float32)


def measured_snr_db(reference: np.ndarray, estimate: np.ndarray) -> float | None:
    if reference.shape != estimate.shape:
        return None
    reference64 = reference.astype(np.float64)
    error64 = estimate.astype(np.float64) - reference64
    signal_power = float(np.mean(reference64**2))
    noise_power = float(np.mean(error64**2))
    if signal_power <= 0.0:
        return None
    if noise_power <= 0.0:
        return 300.0
    return float(10.0 * np.log10(signal_power / noise_power))


def source_audio_path(
    row: dict[str, Any],
    manifest_dir: Path,
    condition: str,
) -> Path:
    if condition == "attack":
        relative = str(row.get("audio_path") or "")
        if not relative:
            raise ValueError(f"Missing audio_path in {manifest_dir / 'metadata.jsonl'}")
        path = safe_relative_path(manifest_dir, relative)
    else:
        raw_path = str(row.get("clean_audio_path") or "")
        if not raw_path:
            raise ValueError(f"Missing clean_audio_path for {row.get('utt_id')}")
        path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def reference_audio_path(row: dict[str, Any]) -> Path | None:
    raw_path = str(row.get("clean_audio_path") or "")
    if not raw_path:
        return None
    path = Path(raw_path).expanduser().resolve()
    return path if path.is_file() else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-run", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--condition", choices=("attack", "clean"), default="attack")
    parser.add_argument("--datasets", nargs="+", default=["all"])
    parser.add_argument("--num-samples-per-dataset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--diagnostic-band-hz", type=float, default=50.0)
    parser.add_argument("--frame-ms", type=float, default=32.0)
    parser.add_argument("--hop-ms", type=float, default=10.0)
    parser.add_argument("--initial-noise-s", type=float, default=0.5)
    parser.add_argument("--initial-noise-quantile", type=float, default=0.5)
    parser.add_argument("--decision-directed-alpha", type=float, default=0.98)
    parser.add_argument("--noise-smoothing", type=float, default=0.98)
    parser.add_argument("--noise-update-threshold", type=float, default=1.5)
    parser.add_argument("--minimum-prior-snr-db", type=float, default=-25.0)
    parser.add_argument("--gain-floor-db", type=float, default=-24.0)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> MMSESTSAConfig:
    return MMSESTSAConfig(
        frame_ms=args.frame_ms,
        hop_ms=args.hop_ms,
        initial_noise_s=args.initial_noise_s,
        initial_noise_quantile=args.initial_noise_quantile,
        decision_directed_alpha=args.decision_directed_alpha,
        noise_smoothing=args.noise_smoothing,
        noise_update_threshold=args.noise_update_threshold,
        minimum_prior_snr_db=args.minimum_prior_snr_db,
        gain_floor_db=args.gain_floor_db,
    )


def discover_datasets(source_root: Path, requested: list[str]) -> list[str]:
    available = sorted(path.parent.name for path in source_root.glob("*/metadata.jsonl"))
    if not available:
        raise FileNotFoundError(f"No manifests under {source_root}")
    if requested == ["all"]:
        return available
    if "all" in requested:
        raise ValueError("Use --datasets all by itself")
    missing = [name for name in requested if name not in available]
    if missing:
        raise ValueError(f"Unknown datasets {missing}; available={available}")
    return list(dict.fromkeys(requested))


def main() -> None:
    args = parse_args()
    source_run = args.source_run.expanduser().resolve()
    output_run = args.output_run.expanduser().resolve()
    if paths_overlap(source_run, output_run):
        raise SystemExit(
            "--output-run must be separate from --source-run; neither path may "
            "contain the other"
        )
    source_root = source_run / "adv" / args.split
    if not source_root.is_dir():
        raise SystemExit(f"Source split not found: {source_root}")
    if args.diagnostic_band_hz <= 0:
        raise SystemExit("--diagnostic-band-hz must be positive")
    try:
        config = build_config(args)
        datasets = discover_datasets(source_root, args.datasets)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

    selected_by_dataset: dict[str, list[dict[str, Any]]] = {}
    for dataset_index, dataset in enumerate(datasets):
        rows = read_jsonl(source_root / dataset / "metadata.jsonl")
        selected_by_dataset[dataset] = select_rows(
            rows,
            args.num_samples_per_dataset,
            args.seed + dataset_index,
        )
    selected_counts = {name: len(rows) for name, rows in selected_by_dataset.items()}
    print(f"[setup] source_run={source_run}")
    print(f"[setup] output_run={output_run}")
    print(f"[setup] condition={args.condition} selected={selected_counts}")
    print(f"[setup] mmse_stsa={config.to_dict()}")
    if args.dry_run:
        for dataset, rows in selected_by_dataset.items():
            manifest_dir = source_root / dataset
            for row in rows:
                source_audio_path(row, manifest_dir, args.condition)
                reference_audio_path(row)
        print("[dry-run] manifests and source audio paths are valid; no files written")
        return

    if output_run.exists() and any(output_run.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"Output run is not empty: {output_run}; pass --overwrite")
        shutil.rmtree(output_run)
    output_root = output_run / "adv" / args.split
    output_root.mkdir(parents=True, exist_ok=True)

    started = time.time()
    dataset_summaries: dict[str, dict[str, Any]] = {}
    for dataset, rows in selected_by_dataset.items():
        manifest_dir = source_root / dataset
        output_dataset_dir = output_root / dataset
        output_rows: list[dict[str, Any]] = []
        input_low_fractions: list[float] = []
        output_low_fractions: list[float] = []
        output_snrs: list[float] = []
        for row_index, row in enumerate(rows, 1):
            utt_id = str(row.get("utt_id") or "").strip()
            if not utt_id:
                raise ValueError(f"Missing utt_id in {manifest_dir / 'metadata.jsonl'}")
            input_path = source_audio_path(row, manifest_dir, args.condition)
            relative_audio = str(row.get("audio_path") or f"audio/{utt_id}.wav")
            relative_path = Path(relative_audio)
            if relative_path.is_absolute() or relative_path.suffix.lower() != ".wav":
                raise ValueError(f"Invalid output audio path: {relative_audio}")
            if relative_path.parts[0] != "audio":
                relative_path = Path("audio") / relative_path.name
            output_path = safe_relative_path(output_dataset_dir, str(relative_path))

            input_audio, sample_rate = load_audio(input_path)
            enhanced_audio = enhance_channels(input_audio, sample_rate, config)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, enhanced_audio, sample_rate, subtype="PCM_16")

            input_mono = flatten_for_stats(input_audio)
            output_mono = flatten_for_stats(enhanced_audio)
            input_low = band_energy_fraction(
                input_mono, sample_rate, args.diagnostic_band_hz
            )
            output_low = band_energy_fraction(
                output_mono, sample_rate, args.diagnostic_band_hz
            )
            reference_path = reference_audio_path(row)
            post_snr: float | None = None
            if reference_path is not None:
                reference, reference_rate = load_audio(reference_path)
                if reference_rate == sample_rate:
                    post_snr = measured_snr_db(reference, enhanced_audio)

            new_row = dict(row)
            original_attack = new_row.get("attack")
            original_snr = new_row.get("snr_db_measured_global")
            original_clipped = new_row.get("clipped_fraction")
            new_row["audio_path"] = str(relative_path)
            new_row["perturbed_audio_path"] = str(relative_path)
            new_row["sample_rate"] = sample_rate
            new_row["num_samples"] = int(enhanced_audio.shape[0])
            new_row["defense"] = {
                "type": "mmse_stsa",
                "implementation": "ephraim_malah_decision_directed",
                "source_condition": args.condition,
                "source_audio_path": str(input_path),
                "config": config.to_dict(),
                "diagnostic_band_hz": args.diagnostic_band_hz,
                "input_low_frequency_energy_fraction": input_low,
                "output_low_frequency_energy_fraction": output_low,
                "input_audio_stats": audio_stats(input_mono),
                "output_audio_stats": audio_stats(output_mono),
                "pre_defense_snr_db_measured_global": original_snr,
                "pre_defense_clipped_fraction": original_clipped,
                "post_defense_snr_db_measured_global": post_snr,
            }
            if args.condition == "clean":
                new_row["source_attack"] = original_attack
                new_row["attack"] = {
                    "type": "none",
                    "condition": "clean_defended",
                }
            new_row["snr_db_measured_global"] = post_snr
            new_row["clipped_fraction"] = audio_stats(output_mono)["clipped_fraction"]
            new_row["audio_stats_adversarial"] = audio_stats(output_mono)
            output_rows.append(new_row)
            input_low_fractions.append(input_low)
            output_low_fractions.append(output_low)
            if post_snr is not None:
                output_snrs.append(post_snr)
            print(
                f"[{dataset} {row_index}/{len(rows)}] {utt_id} "
                f"low_band={input_low:.4f}->{output_low:.4f} "
                f"snr={'--' if post_snr is None else f'{post_snr:.2f}dB'}"
            )

        write_jsonl_atomic(output_dataset_dir / "metadata.jsonl", output_rows)
        dataset_summaries[dataset] = {
            "n": len(output_rows),
            "mean_input_low_frequency_energy_fraction": float(
                np.mean(input_low_fractions)
            ),
            "mean_output_low_frequency_energy_fraction": float(
                np.mean(output_low_fractions)
            ),
            "mean_post_defense_snr_db": (
                float(np.mean(output_snrs)) if output_snrs else None
            ),
        }

    source_config_path = source_run / "config.json"
    source_config = read_json(source_config_path) if source_config_path.is_file() else {}
    output_config = dict(source_config)
    output_config["output_dir"] = str(output_run)
    output_config["source_run"] = str(source_run)
    output_config["defense"] = {
        "type": "mmse_stsa",
        "source_condition": args.condition,
        "config": config.to_dict(),
        "diagnostic_band_hz": args.diagnostic_band_hz,
    }
    write_json_atomic(output_run / "config.json", output_config)
    split_summary = {
        "split": args.split,
        "condition": args.condition,
        "datasets": dataset_summaries,
        "total": sum(summary["n"] for summary in dataset_summaries.values()),
    }
    write_json_atomic(output_root / "summary.json", split_summary)
    write_json_atomic(
        output_run / "run_summary.json",
        {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source_run": str(source_run),
            "output_run": str(output_run),
            "defense": output_config["defense"],
            "split": split_summary,
            "elapsed_seconds": round(time.time() - started, 3),
        },
    )
    print(f"[done] output_run={output_run}")
    print(f"[done] processed={split_summary['total']} files")


if __name__ == "__main__":
    main()
