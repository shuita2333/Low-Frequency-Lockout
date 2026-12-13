from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np


def frame_short_time_energy(audio: np.ndarray, frame_length: int,
                            hop_length: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return mean-square energy and start sample for every frame."""
    n = int(audio.size)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    starts = np.arange(0, n, hop_length, dtype=np.int64)
    energy = np.empty(starts.size, dtype=np.float64)
    audio64 = audio.astype(np.float64, copy=False)
    for i, start in enumerate(starts):
        frame = audio64[start:min(start + frame_length, n)]
        energy[i] = float(np.mean(frame * frame)) if frame.size else 0.0
    return energy, starts


def select_threshold_db(energy_db: np.ndarray, mode: str,
                        relative_threshold_db: float,
                        noise_percentile: float,
                        noise_margin_db: float,
                        peak_margin_db: float,
                        absolute_energy: float) -> Tuple[float, float, float]:
    """Choose a frame-energy threshold and return threshold/peak/noise-floor dB."""
    if energy_db.size == 0:
        return -120.0, -120.0, -120.0
    peak_db = float(np.max(energy_db))
    noise_floor_db = float(np.percentile(energy_db, noise_percentile))
    if mode == "absolute":
        threshold_db = 10.0 * math.log10(max(absolute_energy, 1e-12))
    elif mode == "relative":
        threshold_db = peak_db + relative_threshold_db
    else:
        candidate = max(peak_db + relative_threshold_db,
                        noise_floor_db + noise_margin_db)
        threshold_db = min(peak_db - peak_margin_db, candidate)
    return float(threshold_db), peak_db, noise_floor_db


def attack_segments(l_on_s: float, duty_cycle: float,
                    context_length_s: float) -> List[List[float]]:
    """Build clipped [start, end] attack-on intervals for one context length."""
    l_off_s = l_on_s * (1.0 - duty_cycle) / duty_cycle
    period_s = l_on_s + l_off_s
    segments: List[List[float]] = []
    start = 0.0
    while start < context_length_s:
        segments.append([round(start, 6), round(min(start + l_on_s, context_length_s), 6)])
        start += period_s
    return segments
