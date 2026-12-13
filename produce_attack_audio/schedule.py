from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from .attention_duration import audio_duration_seconds, estimate_attention_durations

from .config import AudioRecord, ScheduleConfig
from .data_io import write_json


def duration_summary(lengths: Sequence[float]) -> Dict[str, float | int | None]:
    arr = np.asarray(lengths, dtype=np.float64)
    if arr.size == 0:
        keys = [
            "mean",
            "std",
            "min",
            "p25",
            "median",
            "p75",
            "p90",
            "p95",
            "max",
            "total",
        ]
        return {key: None for key in keys} | {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
        "total": float(arr.sum()),
    }


def fit_schedule(
    train_records_by_dataset: Dict[str, List[AudioRecord]],
    cfg: ScheduleConfig,
    out_dir: Path,
) -> Dict[str, object]:
    records = [r for rows in train_records_by_dataset.values() for r in rows]
    durations = [audio_duration_seconds(record) for record in records]
    duration_global = duration_summary(durations)
    duration_by_dataset = {
        dataset: duration_summary([audio_duration_seconds(record) for record in rows])
        for dataset, rows in train_records_by_dataset.items()
    }
    attention_rows = estimate_attention_durations(
        records,
        cfg,
        out_dir / "attention_duration_per_file.jsonl",
    )
    segment_durations = np.asarray(
        [float(segment["duration_seconds"])
         for row in attention_rows for segment in row.get("segments", [])],
        dtype=np.float64,
    )
    if segment_durations.size == 0:
        raise RuntimeError("No attention-derived durations were produced")
    # The paper uses the corpus median of all attention-derived intervals.
    l_on = float(np.median(segment_durations))
    l_off = float(l_on * (1.0 - cfg.duty_cycle) / cfg.duty_cycle)
    period = float(l_on + l_off)
    segments = [[0.0, l_on]]
    coverage = l_on / period if period > 0 else 0.0

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "duration_summary.json", {
        "global": duration_global,
        "per_dataset": duration_by_dataset,
        "mean_corpus_duration_s": float(np.mean(durations)),
    })
    summary = {
        "method": {
            "name": "audio_token_attention_boundary_detection",
            "model_family": "qwen2.5-omni",
            "model_path": cfg.duration_model_path,
            "window_seconds": list(cfg.duration_window_seconds),
            "smoothing": "per-scale mean over boundaries within +/- window",
            "aggregation": "corpus median of all detected interval durations",
        },
        "num_audio_files": len(records),
        "detected_interval_duration": duration_summary(segment_durations),
        "mean_corpus_duration_s": float(np.mean(durations)),
        "L_ctx_s": period,
        "L_ctx_source": "one_attack_cycle",
        "L_on_s": l_on,
        "L_off_s": l_off,
        "period_s": period,
        "duty_cycle": cfg.duty_cycle,
        "coverage_measured": coverage,
        "segments_s": [[float(s), float(e)] for s, e in segments],
    }
    write_json(out_dir / "attention_schedule_stats.json", summary)
    return summary
