"""Deterministic low-frequency suppression in the full-signal FFT domain."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LFSuppressionConfig:
    """Settings for an ideal zero-phase low-frequency brick-wall filter."""

    cutoff_hz: float = 20.0
    include_cutoff: bool = True

    def __post_init__(self) -> None:
        if not np.isfinite(self.cutoff_hz) or self.cutoff_hz < 0.0:
            raise ValueError("cutoff_hz must be finite and non-negative")

    def validate_sample_rate(self, sample_rate: int) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.cutoff_hz >= sample_rate / 2.0:
            raise ValueError(
                f"cutoff_hz={self.cutoff_hz} must be below Nyquist "
                f"({sample_rate / 2.0} Hz)"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def suppression_mask(
    num_samples: int,
    sample_rate: int,
    config: LFSuppressionConfig | None = None,
) -> np.ndarray:
    """Return a boolean rFFT-bin mask for bins that must be set to zero."""

    cfg = config or LFSuppressionConfig()
    cfg.validate_sample_rate(sample_rate)
    if num_samples < 0:
        raise ValueError("num_samples must be non-negative")
    frequencies = np.fft.rfftfreq(num_samples, d=1.0 / sample_rate)
    if cfg.include_cutoff:
        return frequencies <= cfg.cutoff_hz
    return frequencies < cfg.cutoff_hz


def suppress_low_frequencies(
    audio: np.ndarray,
    sample_rate: int,
    config: LFSuppressionConfig | None = None,
) -> np.ndarray:
    """Zero all configured low-frequency bins and preserve sample count.

    The transform is applied to the complete waveform rather than short-time
    frames, so the frequency threshold is not limited by an STFT window's bin
    resolution. The output is clipped only when required for valid PCM audio.
    """

    cfg = config or LFSuppressionConfig()
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError(f"audio must be one-dimensional, got shape {samples.shape}")
    cfg.validate_sample_rate(sample_rate)
    if not np.all(np.isfinite(samples)):
        raise ValueError("audio contains NaN or infinite samples")
    if samples.size == 0:
        return samples.copy()

    spectrum = np.fft.rfft(samples.astype(np.float64, copy=False))
    spectrum[suppression_mask(samples.size, sample_rate, cfg)] = 0.0
    filtered = np.fft.irfft(spectrum, n=samples.size)
    filtered = np.clip(filtered, -1.0, 1.0)
    return np.nan_to_num(filtered, nan=0.0, posinf=1.0, neginf=-1.0).astype(
        np.float32,
        copy=False,
    )


def band_energy_fraction(
    audio: np.ndarray,
    sample_rate: int,
    upper_hz: float,
    include_upper: bool = True,
) -> float:
    """Return the real-FFT energy fraction below an upper frequency."""

    samples = np.asarray(audio, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0:
        return 0.0
    if upper_hz < 0.0 or upper_hz >= sample_rate / 2.0:
        raise ValueError("upper_hz must be in [0, Nyquist)")
    spectrum = np.fft.rfft(samples)
    power = np.abs(spectrum) ** 2
    total = float(np.sum(power))
    if total <= 0.0:
        return 0.0
    frequencies = np.fft.rfftfreq(samples.size, d=1.0 / sample_rate)
    selected = frequencies <= upper_hz if include_upper else frequencies < upper_hz
    return float(np.sum(power[selected]) / total)


def audio_stats(audio: np.ndarray) -> dict[str, float]:
    """Return compact JSON-safe waveform statistics."""

    samples = np.asarray(audio, dtype=np.float64)
    if samples.size == 0:
        return {"peak": 0.0, "rms": 0.0, "clipped_fraction": 0.0}
    return {
        "peak": float(np.max(np.abs(samples))),
        "rms": float(np.sqrt(np.mean(samples**2))),
        "clipped_fraction": float(np.mean(np.abs(samples) >= (1.0 - 1.0 / 32768.0))),
    }

