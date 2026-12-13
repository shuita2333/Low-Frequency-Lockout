from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List

from .config import (
    DATASET_FOLDERS,
    DEFAULT_DATA_ROOT,
    DEFAULT_OUTPUT_DIR,
    FrequencyModelConfig,
    MixConfig,
    PipelineConfig,
    ScheduleConfig,
    TemplateConfig,
)
from .data_io import discover_records, write_json, write_jsonl
from .frequency_model import fit_frequency_model
from .mix_export import export_split
from .schedule import fit_schedule
from .template_synthesis import build_global_template


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fit a learned low-frequency attack template on train audio and apply it to target splits.")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--train-split", default="train")
    p.add_argument("--target-splits", nargs="+", default=["test"])
    p.add_argument("--datasets", nargs="+", default=["all"],
                   help="Dataset folder names or 'all'.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max-files-per-dataset", type=int, default=None)

    p.add_argument("--duty-cycle", type=float, default=0.70)
    p.add_argument("--duration-model-path", required=True)
    p.add_argument("--duration-device", default="cuda:0")
    p.add_argument("--duration-allow-download", action="store_true")
    p.add_argument(
        "--duration-window-seconds", type=float, nargs="+", default=[1.0, 5.0, 10.0]
    )

    p.add_argument("--frame-ms", type=float, default=25.0)
    p.add_argument("--hop-ms", type=float, default=10.0)
    p.add_argument("--threshold-mode", choices=("adaptive", "relative", "absolute"), default="adaptive")
    p.add_argument("--relative-threshold-db", type=float, default=-40.0)
    p.add_argument("--noise-percentile", type=float, default=10.0)
    p.add_argument("--noise-margin-db", type=float, default=6.0)
    p.add_argument("--peak-margin-db", type=float, default=3.0)
    p.add_argument("--absolute-energy", type=float, default=1e-6)

    p.add_argument("--low-freq-min-hz", type=float, default=5.0)
    p.add_argument("--low-freq-max-hz", type=float, default=20.0)
    p.add_argument("--num-states", type=int, default=4)
    p.add_argument("--laplace-alpha", type=float, default=1.0)
    p.add_argument("--active-only", action="store_true")

    p.add_argument("--attack-sample-rate", type=int, default=16000)
    p.add_argument("--rms-budget", type=float, default=4.0)
    p.add_argument("--fade-ms", type=float, default=10.0)
    p.add_argument("--template-offset-policy", choices=("start", "hash"), default="start")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> PipelineConfig:
    datasets = DATASET_FOLDERS if args.datasets == ["all"] else args.datasets
    return PipelineConfig(
        data_root=args.data_root,
        train_split=args.train_split,
        target_splits=args.target_splits,
        datasets=datasets,
        output_dir=args.output_dir,
        seed=args.seed,
        overwrite=args.overwrite,
        max_files_per_dataset=args.max_files_per_dataset,
        schedule=ScheduleConfig(
            duty_cycle=args.duty_cycle,
            duration_model_path=args.duration_model_path,
            duration_device=args.duration_device,
            duration_local_files_only=not args.duration_allow_download,
            duration_window_seconds=tuple(args.duration_window_seconds),
        ),
        frequency=FrequencyModelConfig(
            frame_ms=args.frame_ms,
            hop_ms=args.hop_ms,
            threshold_mode=args.threshold_mode,
            relative_threshold_db=args.relative_threshold_db,
            noise_percentile=args.noise_percentile,
            noise_margin_db=args.noise_margin_db,
            peak_margin_db=args.peak_margin_db,
            absolute_energy=args.absolute_energy,
            low_freq_min_hz=args.low_freq_min_hz,
            low_freq_max_hz=args.low_freq_max_hz,
            num_states=args.num_states,
            laplace_alpha=args.laplace_alpha,
            active_only=args.active_only,
        ),
        template=TemplateConfig(
            sample_rate=args.attack_sample_rate,
            rms_budget=args.rms_budget,
            fade_ms=args.fade_ms,
        ),
        mix=MixConfig(template_offset_policy=args.template_offset_policy),
    )


def validate_config(cfg: PipelineConfig) -> None:
    if not cfg.data_root.is_dir():
        raise SystemExit(f"data root not found: {cfg.data_root}")
    if cfg.output_dir.exists():
        if cfg.overwrite:
            shutil.rmtree(cfg.output_dir)
        else:
            raise SystemExit(f"output dir already exists: {cfg.output_dir}; use --overwrite")
    if not 0 < cfg.schedule.duty_cycle <= 1:
        raise SystemExit("--duty-cycle must be in (0,1]")
    if not cfg.schedule.duration_model_path:
        raise SystemExit("--duration-model-path is required")
    if any(value <= 0 for value in cfg.schedule.duration_window_seconds):
        raise SystemExit("--duration-window-seconds values must be positive")
    if cfg.frequency.num_states < 2:
        raise SystemExit("--num-states must be >= 2")
    if cfg.frequency.low_freq_max_hz <= cfg.frequency.low_freq_min_hz:
        raise SystemExit("--low-freq-max-hz must be larger than --low-freq-min-hz")
    if cfg.frequency.laplace_alpha <= 0:
        raise SystemExit("--laplace-alpha must be positive")
    if cfg.template.sample_rate <= 0:
        raise SystemExit("--attack-sample-rate must be positive")
    if cfg.template.rms_budget <= 0:
        raise SystemExit("--rms-budget must be positive")


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    validate_config(cfg)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(cfg.output_dir / "config.json", cfg.to_jsonable())

    print(f"[setup] output_dir={cfg.output_dir}")
    print(f"[setup] datasets={cfg.datasets} train_split={cfg.train_split} target_splits={cfg.target_splits}")

    train_records = discover_records(cfg.data_root, cfg.train_split, cfg.datasets, cfg.max_files_per_dataset)
    if not train_records:
        raise SystemExit("No training records found")
    print(f"[train] datasets={list(train_records)} files={sum(len(v) for v in train_records.values())}")

    train_stats_dir = cfg.output_dir / "train_stats"
    schedule_summary = fit_schedule(train_records, cfg.schedule, train_stats_dir)
    print(f"[schedule] cycle={schedule_summary['period_s']:.4f}s L_on={schedule_summary['L_on_s']:.4f}s "
          f"L_off={schedule_summary['L_off_s']:.4f}s segments={len(schedule_summary['segments_s'])}")

    freq_summary = fit_frequency_model(train_records, cfg.frequency, train_stats_dir)
    state_model = freq_summary["low_frequency_state_model"]
    print(f"[state] p={state_model['state_proportions']} switch_rate={state_model['switch_rate']:.4f}")

    template, template_summary, segment_infos = build_global_template(
        schedule_summary, state_model, cfg.template,
        cfg.output_dir / "templates")
    print(f"[template] samples={template.size} coverage={template_summary['duty_cycle_measured_nonzero']:.4f} "
          f"peak={template_summary['audio_stats']['peak']}")

    attack_info = {
        "type": "learned_low_frequency_state_template",
        "template_path": str(cfg.output_dir / "templates" / "global_template.npy"),
        "template_preview_path": str(cfg.output_dir / "templates" / "global_template.wav"),
        "L_ctx_s": schedule_summary["L_ctx_s"],
        "L_on_s": schedule_summary["L_on_s"],
        "L_off_s": schedule_summary["L_off_s"],
        "period_s": schedule_summary["period_s"],
        "mean_corpus_duration_s": schedule_summary["mean_corpus_duration_s"],
        "state_sequence_length": "round(active_interval_duration / mean_corpus_duration_s) + 1",
        "duty_cycle": schedule_summary["duty_cycle"],
        "low_freq_min_hz": cfg.frequency.low_freq_min_hz,
        "low_freq_max_hz": cfg.frequency.low_freq_max_hz,
        "num_states": cfg.frequency.num_states,
        "freq_states_hz": state_model["freq_states_hz"],
        "rms_budget": cfg.template.rms_budget,
        "fade_ms": cfg.template.fade_ms,
        "template_offset_policy": cfg.mix.template_offset_policy,
    }

    all_file_stats = []
    adv_summary: Dict[str, object] = {"splits": {}, "total": 0}
    for split in cfg.target_splits:
        records = discover_records(cfg.data_root, split, cfg.datasets, cfg.max_files_per_dataset)
        if not records:
            print(f"[warn] no records found for split={split}")
            continue
        split_result = export_split(records, template, cfg.template.sample_rate,
                                    cfg.output_dir / "adv" / split, cfg.mix, attack_info)
        all_file_stats.extend(split_result["per_file_stats"])
        adv_summary["splits"][split] = split_result["summary"]
        adv_summary["total"] = int(adv_summary["total"]) + int(split_result["summary"]["total"])
        print(f"[export:{split}] wrote {split_result['summary']['total']} adversarial WAVs")

    verification_dir = cfg.output_dir / "verification"
    write_jsonl(verification_dir / "per_file_audio_stats.jsonl", all_file_stats)
    run_summary = {
        "config": cfg.to_jsonable(),
        "train_files": sum(len(v) for v in train_records.values()),
        "schedule": schedule_summary,
        "state_model": state_model,
        "template": template_summary,
        "adv": adv_summary,
    }
    write_json(cfg.output_dir / "run_summary.json", run_summary)
    print(f"[done] run_summary={cfg.output_dir / 'run_summary.json'}")


if __name__ == "__main__":
    main()
