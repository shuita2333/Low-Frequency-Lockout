from __future__ import annotations

import math
from typing import Dict, Iterable, List

import numpy as np


def frame_starts(num_samples: int, hop_length: int) -> np.ndarray:
    if num_samples <= 0:
        return np.empty(0, dtype=np.int64)
    return np.arange(0, num_samples, hop_length, dtype=np.int64)


def spectral_centroid_sequence(audio: np.ndarray, sample_rate: int,
                               frame_length: int, hop_length: int,
                               eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Compute spectral centroid in Hz for each frame."""
    starts = frame_starts(int(audio.size), hop_length)
    if starts.size == 0:
        return np.empty(0, dtype=np.float64), starts
    window = np.hanning(frame_length).astype(np.float64)
    freqs = np.fft.rfftfreq(frame_length, d=1.0 / sample_rate)
    centroids = np.empty(starts.size, dtype=np.float64)
    audio64 = audio.astype(np.float64, copy=False)
    for i, start in enumerate(starts):
        frame = audio64[start:min(start + frame_length, audio64.size)]
        if frame.size < frame_length:
            padded = np.zeros(frame_length, dtype=np.float64)
            padded[:frame.size] = frame
            frame = padded
        frame = frame * window
        mag = np.abs(np.fft.rfft(frame))
        denom = float(np.sum(mag))
        centroids[i] = 0.0 if denom <= eps else float(np.sum(freqs * mag) / denom)
    return centroids, starts


def map_values_to_states(values: np.ndarray, g_min: float, g_max: float,
                         num_states: int) -> np.ndarray:
    """Map frequency-fluctuation values to integer states in [0, n-1]."""
    if values.size == 0:
        return np.empty(0, dtype=np.int16)
    if g_max <= g_min:
        return np.zeros(values.size, dtype=np.int16)
    z = (values.astype(np.float64) - g_min) / (g_max - g_min)
    z = np.clip(z, 0.0, 1.0)
    states = np.floor(num_states * z).astype(np.int16)
    return np.minimum(states, num_states - 1)


def build_state_sequences(sequences: Dict[str, np.ndarray], g_min: float,
                          g_max: float, num_states: int) -> Dict[str, np.ndarray]:
    return {key: map_values_to_states(values, g_min, g_max, num_states)
            for key, values in sequences.items()}


def estimate_state_model(state_sequences: Iterable[np.ndarray],
                         num_states: int, laplace_alpha: float = 1.0) -> Dict[str, object]:
    """Estimate the Laplace-smoothed transition model from corpus states."""
    if laplace_alpha <= 0:
        raise ValueError("laplace_alpha must be positive")
    counts = np.zeros(num_states, dtype=np.int64)
    transition_counts = np.zeros((num_states, num_states), dtype=np.int64)
    switch_count = 0
    transition_count = 0
    for seq in state_sequences:
        if seq.size == 0:
            continue
        counts += np.bincount(seq.astype(np.int64), minlength=num_states)
        if seq.size < 2:
            continue
        src = seq[:-1].astype(np.int64)
        dst = seq[1:].astype(np.int64)
        np.add.at(transition_counts, (src, dst), 1)
        switch_count += int(np.sum(src != dst))
        transition_count += int(src.size)
    total = int(counts.sum())
    proportions = (counts / total) if total > 0 else np.full(num_states, 1.0 / num_states)
    row_sums = transition_counts.sum(axis=1, keepdims=True)
    transition_matrix = (transition_counts.astype(np.float64) + laplace_alpha) / (
        row_sums.astype(np.float64) + num_states * laplace_alpha
    )
    return {
        "state_counts": counts,
        "state_proportions": proportions.astype(np.float64),
        "switch_count": switch_count,
        "transition_count": transition_count,
        "switch_rate": float(switch_count / transition_count) if transition_count else 0.0,
        "transition_counts": transition_counts,
        "transition_matrix": transition_matrix,
        "laplace_alpha": float(laplace_alpha),
    }


def decode_most_likely_state_sequence(
    transition_matrix: np.ndarray,
    length: int,
    initial_probs: np.ndarray | None = None,
) -> np.ndarray:
    """Viterbi decode with the paper's hard adjacent-state-change constraint."""
    q = np.asarray(transition_matrix, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] != q.shape[1]:
        raise ValueError("transition_matrix must be square")
    if length <= 0:
        return np.empty(0, dtype=np.int16)
    n = q.shape[0]
    log_q = np.log(np.maximum(q, 1e-300))
    log_q[np.eye(n, dtype=bool)] = -np.inf
    if initial_probs is None:
        initial = np.full(n, -np.log(n), dtype=np.float64)
    else:
        p = np.asarray(initial_probs, dtype=np.float64)
        if p.shape != (n,) or np.any(p < 0) or p.sum() <= 0:
            raise ValueError("initial_probs must be a nonnegative vector")
        initial = np.log(np.maximum(p / p.sum(), 1e-300))
    if length == 1:
        return np.asarray([int(np.argmax(initial))], dtype=np.int16)
    scores = initial.copy()
    backpointers = np.zeros((length, n), dtype=np.int16)
    for step in range(1, length):
        candidates = scores[:, None] + log_q
        backpointers[step] = np.argmax(candidates, axis=0).astype(np.int16)
        scores = np.max(candidates, axis=0)
    states = np.empty(length, dtype=np.int16)
    states[-1] = int(np.argmax(scores))
    for step in range(length - 1, 0, -1):
        states[step - 1] = backpointers[step, states[step]]
    return states


def apply_fade(waveform: np.ndarray, sample_rate: int, fade_ms: float) -> np.ndarray:
    if fade_ms <= 0 or waveform.size == 0:
        return waveform.astype(np.float32, copy=False)
    out = waveform.astype(np.float64, copy=True)
    fade_n = max(1, int(round(sample_rate * fade_ms / 1000.0)))
    fade_n = min(fade_n, waveform.size // 2)
    if fade_n <= 0:
        return out.astype(np.float32)
    out[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float64)
    out[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float64)
    return out.astype(np.float32)


def synthesize_lowfreq_waveform(state_sequence: np.ndarray, freq_states_hz: np.ndarray,
                                duration_s: float, sample_rate: int,
                                amplitude: float, fade_ms: float) -> np.ndarray:
    """Synthesize a phase-continuous sine with frequency determined by states."""
    if state_sequence.size == 0:
        return np.empty(0, dtype=np.float32)
    total_samples = max(1, int(round(duration_s * sample_rate)))
    per_sample_freq = np.repeat(
        freq_states_hz[state_sequence.astype(np.int64)],
        int(math.ceil(total_samples / state_sequence.size)),
    )[:total_samples]
    phase = 2.0 * math.pi * np.cumsum(per_sample_freq, dtype=np.float64) / sample_rate
    waveform = amplitude * np.sin(phase - (2.0 * math.pi * per_sample_freq[0] / sample_rate))
    return apply_fade(waveform.astype(np.float32), sample_rate, fade_ms)
