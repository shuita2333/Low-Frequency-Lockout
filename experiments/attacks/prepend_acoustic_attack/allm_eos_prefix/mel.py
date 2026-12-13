from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


class DifferentiableWhisperMel(torch.nn.Module):
    """Differentiable Whisper-style log-Mel matching the model processors."""

    def __init__(self, feature_extractor: Any, device: torch.device) -> None:
        super().__init__()
        self.n_fft = int(getattr(feature_extractor, "n_fft", 400))
        self.hop_length = int(getattr(feature_extractor, "hop_length", 160))
        self.dither = float(getattr(feature_extractor, "dither", 0.0))
        self.dynamic_log_norm = bool(getattr(feature_extractor, "dynamic_log_norm", True))
        self.dynamic_range_db = float(getattr(feature_extractor, "dynamic_range_db", 8.0))
        self.log_floor_db = float(getattr(feature_extractor, "log_floor_db", -10.0))

        mel_filters = np.asarray(feature_extractor.mel_filters, dtype=np.float32)
        expected_bins = 1 + self.n_fft // 2
        if mel_filters.shape[0] == expected_bins:
            mel_filters = mel_filters.T
        if mel_filters.ndim != 2 or mel_filters.shape[1] != expected_bins:
            raise ValueError(
                f"Unexpected mel filter shape {mel_filters.shape}; expected (*, {expected_bins})"
            )
        self.register_buffer("window", torch.hann_window(self.n_fft, device=device))
        self.register_buffer("mel_filters", torch.from_numpy(mel_filters).to(device))

    def forward(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 2:
            raise ValueError(f"Expected waveform shape (B, T), got {tuple(waveform.shape)}")
        waveform = waveform.float()
        if self.dither:
            waveform = waveform + self.dither * torch.randn_like(waveform)
        remainder = waveform.shape[-1] % self.hop_length
        if remainder:
            waveform = F.pad(waveform, (0, self.hop_length - remainder))
        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            return_complex=True,
            center=True,
            pad_mode="reflect",
        )
        power = stft[..., :-1].abs().square()
        mel_spec = self.mel_filters @ power
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        if self.dynamic_log_norm:
            threshold = log_spec.amax(dim=(1, 2), keepdim=True) - self.dynamic_range_db
            log_spec = torch.maximum(log_spec, threshold)
        else:
            log_spec = torch.clamp(log_spec, min=self.log_floor_db)
        log_spec = (log_spec + 4.0) / 4.0
        lengths = torch.full(
            (waveform.shape[0],),
            log_spec.shape[-1],
            device=waveform.device,
            dtype=torch.long,
        )
        return log_spec, lengths


class DifferentiableStepMel(torch.nn.Module):
    """Differentiable 128-bin frontend used by Step-Audio-2."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        import librosa

        filters = librosa.filters.mel(sr=16_000, n_fft=400, n_mels=128)
        self.register_buffer("window", torch.hann_window(400, device=device))
        self.register_buffer("mel_filters", torch.from_numpy(filters).float().to(device))

    def forward(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 2:
            raise ValueError(f"Expected waveform shape (B, T), got {tuple(waveform.shape)}")
        waveform = F.pad(waveform.float(), (0, 479))
        stft = torch.stft(
            waveform,
            n_fft=400,
            hop_length=160,
            window=self.window,
            return_complex=True,
            center=True,
            pad_mode="reflect",
        )
        power = stft[..., :-1].abs().square()
        mel_spec = self.mel_filters @ power
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        threshold = log_spec.amax(dim=(1, 2), keepdim=True) - 8.0
        log_spec = torch.maximum(log_spec, threshold)
        log_spec = (log_spec + 4.0) / 4.0
        lengths = torch.full(
            (waveform.shape[0],),
            log_spec.shape[-1] - 2,
            device=waveform.device,
            dtype=torch.long,
        )
        return log_spec, lengths
