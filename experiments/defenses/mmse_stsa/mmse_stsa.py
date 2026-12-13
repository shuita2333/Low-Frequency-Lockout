"""Single-channel MMSE-STSA speech enhancement.

This module implements the Ephraim-Malah short-time spectral amplitude
estimator with decision-directed a-priori SNR estimation.  It intentionally
contains no project-specific path handling so the DSP core can be tested and
reused independently from the batch runner.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import signal, special


@dataclass(frozen=True)
class MMSESTSAConfig:
    """Numerical settings for MMSE-STSA enhancement."""

    frame_ms: float = 32.0
    hop_ms: float = 10.0
    initial_noise_s: float = 0.5
    initial_noise_quantile: float = 0.5
    decision_directed_alpha: float = 0.98
    noise_smoothing: float = 0.98
    noise_update_threshold: float = 1.5
    minimum_prior_snr_db: float = -25.0
    gain_floor_db: float = -24.0
    maximum_gain: float = 1.0
    epsilon: float = 1e-12

    def __post_init__(self) -> None:
        if self.frame_ms <= 0 or self.hop_ms <= 0:
            raise ValueError("frame_ms and hop_ms must be positive")
        if self.hop_ms >= self.frame_ms:
            raise ValueError("hop_ms must be smaller than frame_ms")
        if self.initial_noise_s <= 0:
            raise ValueError("initial_noise_s must be positive")
        if not 0.0 <= self.initial_noise_quantile <= 1.0:
            raise ValueError("initial_noise_quantile must be in [0, 1]")
        for name, value in (
            ("decision_directed_alpha", self.decision_directed_alpha),
            ("noise_smoothing", self.noise_smoothing),
        ):
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")
        if self.noise_update_threshold <= 0:
            raise ValueError("noise_update_threshold must be positive")
        if not 0.0 < self.maximum_gain <= 4.0:
            raise ValueError("maximum_gain must be in (0, 4]")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _next_power_of_two(value: int) -> int:
    return 1 << max(0, value - 1).bit_length()


def _mmse_stsa_gain(
    posterior_snr: np.ndarray,
    prior_snr: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    """Return the Ephraim-Malah MMSE short-time amplitude gain.

    ``i0e`` and ``i1e`` include the exponential scaling needed by the
    closed-form estimator and avoid overflow for high-SNR bins.
    """

    gamma = np.maximum(posterior_snr, epsilon)
    xi = np.maximum(prior_snr, epsilon)
    # ``i0e``/``i1e`` are exponentially scaled and remain stable for large
    # arguments.  Clipping ``nu`` to a small constant would break the
    # high-SNR asymptote: the numerator would be capped while ``gamma`` in the
    # denominator kept growing, incorrectly forcing newly appearing speech
    # bins down to the gain floor.
    nu = np.clip(gamma * xi / (1.0 + xi), epsilon, 1e12)
    half_nu = 0.5 * nu
    bessel_term = (1.0 + nu) * special.i0e(half_nu) + nu * special.i1e(half_nu)
    gain = np.sqrt(np.pi * nu) * bessel_term / (2.0 * gamma)
    return np.nan_to_num(gain, nan=0.0, posinf=1.0, neginf=0.0)


def enhance_audio(
    audio: np.ndarray,
    sample_rate: int,
    config: MMSESTSAConfig | None = None,
) -> np.ndarray:
    """Enhance a mono waveform and preserve its exact sample count.

    Args:
        audio: One-dimensional real waveform, normally scaled to ``[-1, 1]``.
        sample_rate: Positive sampling rate in Hz.
        config: Optional estimator settings.

    Returns:
        A finite ``float32`` waveform with the same length as ``audio``.
    """

    cfg = config or MMSESTSAConfig()
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError(f"audio must be one-dimensional, got shape {samples.shape}")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not np.all(np.isfinite(samples)):
        raise ValueError("audio contains NaN or infinite samples")
    if samples.size == 0:
        return samples.copy()
    if not np.any(samples):
        return np.zeros_like(samples)

    original_length = int(samples.size)
    frame_length = max(16, int(round(sample_rate * cfg.frame_ms / 1000.0)))
    hop_length = max(1, int(round(sample_rate * cfg.hop_ms / 1000.0)))
    if hop_length >= frame_length:
        raise ValueError("the selected sample rate makes hop length >= frame length")
    fft_length = _next_power_of_two(frame_length)
    padded = samples
    if padded.size < frame_length:
        padded = np.pad(padded, (0, frame_length - padded.size))

    _, _, spectrum = signal.stft(
        padded,
        fs=sample_rate,
        window="hann",
        nperseg=frame_length,
        noverlap=frame_length - hop_length,
        nfft=fft_length,
        boundary="zeros",
        padded=True,
        return_onesided=True,
    )
    power = np.abs(spectrum) ** 2
    noise_frames = max(1, int(round(cfg.initial_noise_s * sample_rate / hop_length)))
    noise_frames = min(noise_frames, power.shape[1])
    noise_psd = np.quantile(
        power[:, :noise_frames],
        cfg.initial_noise_quantile,
        axis=1,
    )
    numerical_floor = max(cfg.epsilon, float(np.max(power)) * 1e-12)
    noise_psd = np.maximum(noise_psd, numerical_floor)

    minimum_prior_snr = 10.0 ** (cfg.minimum_prior_snr_db / 10.0)
    gain_floor = 10.0 ** (cfg.gain_floor_db / 20.0)
    enhanced_spectrum = np.empty_like(spectrum)
    previous_gain = np.ones(power.shape[0], dtype=np.float64)
    previous_posterior_snr = np.ones(power.shape[0], dtype=np.float64)

    for frame_index in range(power.shape[1]):
        frame_power = power[:, frame_index]
        posterior_snr = np.maximum(frame_power / noise_psd, cfg.epsilon)
        maximum_likelihood_prior = np.maximum(posterior_snr - 1.0, 0.0)
        if frame_index == 0:
            prior_snr = maximum_likelihood_prior
        else:
            decision_directed = (
                previous_gain**2 * previous_posterior_snr
            )
            prior_snr = (
                cfg.decision_directed_alpha * decision_directed
                + (1.0 - cfg.decision_directed_alpha) * maximum_likelihood_prior
            )
        prior_snr = np.maximum(prior_snr, minimum_prior_snr)

        gain = _mmse_stsa_gain(posterior_snr, prior_snr, cfg.epsilon)
        gain = np.clip(gain, gain_floor, cfg.maximum_gain)
        enhanced_spectrum[:, frame_index] = gain * spectrum[:, frame_index]

        noise_only_bins = posterior_snr < cfg.noise_update_threshold
        updated_noise = (
            cfg.noise_smoothing * noise_psd
            + (1.0 - cfg.noise_smoothing) * frame_power
        )
        noise_psd = np.where(noise_only_bins, updated_noise, noise_psd)
        noise_psd = np.maximum(noise_psd, numerical_floor)
        previous_gain = gain
        previous_posterior_snr = posterior_snr

    _, enhanced = signal.istft(
        enhanced_spectrum,
        fs=sample_rate,
        window="hann",
        nperseg=frame_length,
        noverlap=frame_length - hop_length,
        nfft=fft_length,
        input_onesided=True,
        boundary=True,
    )
    if enhanced.size < original_length:
        enhanced = np.pad(enhanced, (0, original_length - enhanced.size))
    enhanced = enhanced[:original_length]
    enhanced = np.clip(enhanced, -1.0, 1.0)
    return np.nan_to_num(enhanced, nan=0.0, posinf=1.0, neginf=-1.0).astype(
        np.float32,
        copy=False,
    )


def band_energy_fraction(
    audio: np.ndarray,
    sample_rate: int,
    upper_hz: float = 50.0,
) -> float:
    """Return the fraction of real-FFT energy at or below ``upper_hz``."""

    samples = np.asarray(audio, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0:
        return 0.0
    spectrum = np.fft.rfft(samples)
    power = np.abs(spectrum) ** 2
    total = float(np.sum(power))
    if total <= 0.0:
        return 0.0
    frequencies = np.fft.rfftfreq(samples.size, d=1.0 / sample_rate)
    return float(np.sum(power[frequencies <= upper_hz]) / total)


def audio_stats(audio: np.ndarray) -> dict[str, float]:
    """Return compact, JSON-safe waveform statistics."""

    samples = np.asarray(audio, dtype=np.float64)
    if samples.size == 0:
        return {"peak": 0.0, "rms": 0.0, "clipped_fraction": 0.0}
    return {
        "peak": float(np.max(np.abs(samples))),
        "rms": float(np.sqrt(np.mean(samples**2))),
        "clipped_fraction": float(np.mean(np.abs(samples) >= (1.0 - 1.0 / 32768.0))),
    }
