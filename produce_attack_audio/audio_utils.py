from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Dict, Optional

import numpy as np


def write_int16_wav(path: Path, signal: np.ndarray, sample_rate: int) -> None:
    """Write mono float audio in [-1, 1] as PCM16 WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm_i16 = (np.clip(signal, -1.0, 1.0) * 32767.0).round().astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_i16.tobytes())


def audio_stats(signal: np.ndarray) -> Dict[str, float]:
    """Return peak/RMS statistics for a float waveform."""
    if signal.size == 0:
        return {"peak": 0.0, "rms": 0.0, "peak_dbfs": float("-inf"), "rms_dbfs": float("-inf")}
    peak = float(np.max(np.abs(signal)))
    rms = float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))
    peak_dbfs = 20.0 * math.log10(peak) if peak > 0 else float("-inf")
    rms_dbfs = 20.0 * math.log10(rms) if rms > 0 else float("-inf")
    return {
        "peak": round(peak, 8),
        "rms": round(rms, 8),
        "peak_dbfs": round(peak_dbfs, 4) if math.isfinite(peak_dbfs) else peak_dbfs,
        "rms_dbfs": round(rms_dbfs, 4) if math.isfinite(rms_dbfs) else rms_dbfs,
    }


def normalize_rms_budget(signal: np.ndarray, target_rms: float) -> tuple[np.ndarray, Dict[str, float]]:
    """Center a complete perturbation and enforce the paper's RMS budget."""
    if target_rms <= 0 or not math.isfinite(target_rms):
        raise ValueError("target_rms must be finite and positive")
    centered = signal.astype(np.float64, copy=True)
    dc = float(centered.mean()) if centered.size else 0.0
    centered -= dc
    before = float(np.sqrt(np.mean(centered ** 2))) if centered.size else 0.0
    if before <= 0:
        raise ValueError("cannot normalize a zero perturbation")
    scale = float(target_rms / before)
    normalized = (centered * scale).astype(np.float32)
    return normalized, {
        "removed_dc": dc,
        "rms_before": before,
        "rms_after": float(np.sqrt(np.mean(normalized.astype(np.float64) ** 2))),
        "scale": scale,
    }


def measured_snr_db(clean: np.ndarray, mixed: np.ndarray,
                    mask: Optional[np.ndarray] = None) -> float:
    """Measure SNR against a clean waveform, optionally restricted by a mask."""
    clean64 = clean.astype(np.float64)
    mixed64 = mixed.astype(np.float64)
    if mask is not None:
        if not mask.any():
            return float("nan")
        clean64 = clean64[mask]
        mixed64 = mixed64[mask]
    noise = mixed64 - clean64
    sp = float(np.mean(clean64 ** 2))
    npow = float(np.mean(noise ** 2))
    if npow <= 0.0:
        return float("inf")
    if sp <= 0.0:
        return float("-inf")
    return 10.0 * math.log10(sp / npow)
