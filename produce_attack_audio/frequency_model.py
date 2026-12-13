from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

from .activity_utils import frame_short_time_energy, select_threshold_db
from .frequency_utils import (
    build_state_sequences,
    estimate_state_model,
    spectral_centroid_sequence,
)

from .config import AudioRecord, FrequencyModelConfig
from .data_io import read_audio_mono, write_json


def _summary(arr: np.ndarray, suffix: str) -> Dict[str, float | int | None]:
    arr = np.asarray(arr, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {f"n_{suffix}": 0, f"mean_{suffix}": None, f"std_{suffix}": None,
                f"min_{suffix}": None, f"p25_{suffix}": None, f"median_{suffix}": None,
                f"p75_{suffix}": None, f"p90_{suffix}": None, f"p95_{suffix}": None,
                f"max_{suffix}": None}
    return {
        f"n_{suffix}": int(arr.size),
        f"mean_{suffix}": float(arr.mean()),
        f"std_{suffix}": float(arr.std()),
        f"min_{suffix}": float(arr.min()),
        f"p25_{suffix}": float(np.percentile(arr, 25)),
        f"median_{suffix}": float(np.median(arr)),
        f"p75_{suffix}": float(np.percentile(arr, 75)),
        f"p90_{suffix}": float(np.percentile(arr, 90)),
        f"p95_{suffix}": float(np.percentile(arr, 95)),
        f"max_{suffix}": float(arr.max()),
    }


def extract_centroid_values(
    record: AudioRecord, freq_cfg: FrequencyModelConfig
) -> Tuple[np.ndarray, Dict[str, object]]:
    audio, sr = read_audio_mono(record.audio_path)
    frame_len = max(1, int(round(freq_cfg.frame_ms * sr / 1000.0)))
    hop_len = max(1, int(round(freq_cfg.hop_ms * sr / 1000.0)))
    centroids, _ = spectral_centroid_sequence(audio, sr, frame_len, hop_len)
    active_frames = int(centroids.size)
    if freq_cfg.active_only:
        energy, _ = frame_short_time_energy(audio, frame_len, hop_len)
        energy_db = 10.0 * np.log10(np.maximum(energy, 1e-12))
        threshold_db, _, _ = select_threshold_db(
            energy_db,
            freq_cfg.threshold_mode,
            freq_cfg.relative_threshold_db,
            freq_cfg.noise_percentile,
            freq_cfg.noise_margin_db,
            freq_cfg.peak_margin_db,
            freq_cfg.absolute_energy,
        )
        active = energy_db > threshold_db
        values = centroids[active]
        active_frames = int(active.sum())
    else:
        values = centroids
    deltas = np.abs(np.diff(values)) if values.size >= 2 else np.empty(0, dtype=np.float64)
    meta = {
        "dataset": record.folder_dataset,
        "utt_id": record.utt_id,
        "audio_path": str(record.audio_path),
        "sample_rate": sr,
        "duration_s": float(audio.size / sr) if sr else 0.0,
        "num_frames": int(centroids.size),
        "active_frames": active_frames,
        "centroid_median_hz": float(np.median(values)) if values.size else None,
        "centroid_mean_hz": float(np.mean(values)) if values.size else None,
        "delta_median_hz": float(np.median(deltas)) if deltas.size else None,
    }
    return values.astype(np.float32), meta


def write_per_file_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def fit_frequency_model(train_records_by_dataset: Dict[str, List[AudioRecord]],
                        freq_cfg: FrequencyModelConfig,
                        out_dir: Path) -> Dict[str, object]:
    sequences: Dict[str, np.ndarray] = {}
    sequence_meta: List[Dict[str, object]] = []
    per_file_rows: List[Dict[str, object]] = []
    per_dataset_keys: Dict[str, List[str]] = {}
    idx = 0
    for dataset, records in train_records_by_dataset.items():
        per_dataset_keys[dataset] = []
        for record in records:
            values, meta = extract_centroid_values(record, freq_cfg)
            key = f"seq_{idx:06d}"
            sequences[key] = values
            meta = dict(meta)
            meta["key"] = key
            meta["num_values"] = int(values.size)
            sequence_meta.append(meta)
            per_file_rows.append(meta)
            per_dataset_keys[dataset].append(key)
            idx += 1

    pooled = np.concatenate(list(sequences.values())) if sequences else np.empty(0, dtype=np.float32)
    if pooled.size == 0:
        raise RuntimeError("No centroid values extracted")
    g_min = float(np.min(pooled))
    g_max = float(np.max(pooled))
    state_sequences = build_state_sequences(sequences, g_min, g_max, freq_cfg.num_states)
    pooled_states = np.concatenate(list(state_sequences.values())) if state_sequences else np.empty(0, dtype=np.int16)
    model = estimate_state_model(
        state_sequences.values(), freq_cfg.num_states, freq_cfg.laplace_alpha
    )
    freq_states_hz = np.linspace(freq_cfg.low_freq_min_hz, freq_cfg.low_freq_max_hz,
                                freq_cfg.num_states, dtype=np.float64)

    per_dataset = {}
    for dataset, keys in per_dataset_keys.items():
        ds_vals = np.concatenate([sequences[k] for k in keys]) if keys else np.empty(0)
        ds_model = estimate_state_model(
            (state_sequences[k] for k in keys), freq_cfg.num_states, freq_cfg.laplace_alpha
        )
        per_dataset[dataset] = {
            "num_audio_files": len(keys),
            "centroid_hz": _summary(ds_vals, "centroid_hz"),
            "state_counts": ds_model["state_counts"].tolist(),
            "state_proportions": ds_model["state_proportions"].tolist(),
            "switch_rate": ds_model["switch_rate"],
            "switch_count": ds_model["switch_count"],
            "transition_count": ds_model["transition_count"],
        }

    result = {
        "method": {
            "frequency_fluctuation": "spectral_centroid_hz",
            "active_only": freq_cfg.active_only,
            "low_freq_min_hz": freq_cfg.low_freq_min_hz,
            "low_freq_max_hz": freq_cfg.low_freq_max_hz,
            "num_states": freq_cfg.num_states,
            "laplace_alpha": freq_cfg.laplace_alpha,
        },
        "num_audio_files": len(sequence_meta),
        "global": {"centroid_hz": _summary(pooled, "centroid_hz")},
        "low_frequency_state_model": {
            "num_states": freq_cfg.num_states,
            "laplace_alpha": freq_cfg.laplace_alpha,
            "g_min_hz": g_min,
            "g_max_hz": g_max,
            "freq_states_hz": freq_states_hz.tolist(),
            "state_counts": model["state_counts"].tolist(),
            "state_proportions": model["state_proportions"].tolist(),
            "switch_count": model["switch_count"],
            "transition_count": model["transition_count"],
            "switch_rate": model["switch_rate"],
            "transition_counts": model["transition_counts"].tolist(),
            "transition_matrix": model["transition_matrix"].tolist(),
        },
        "per_dataset": per_dataset,
        "sequence_meta": sequence_meta,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "frequency_fluctuation_stats.json", result)
    write_json(out_dir / "state_model.json", result["low_frequency_state_model"])
    write_per_file_csv(out_dir / "frequency_fluctuation_per_file.csv", per_file_rows)
    np.savez_compressed(
        out_dir / "frequency_fluctuation_sequences.npz",
        all_g=pooled,
        all_states=pooled_states,
        freq_states_hz=freq_states_hz,
        state_counts=model["state_counts"],
        state_proportions=model["state_proportions"],
        transition_counts=model["transition_counts"],
        transition_matrix=model["transition_matrix"],
        sequence_meta_json=json.dumps(sequence_meta, ensure_ascii=False),
        **sequences,
        **{f"state_{k}": v for k, v in state_sequences.items()},
    )
    return result
