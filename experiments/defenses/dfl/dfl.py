"""PyTorch inference port of the official Deep Feature Loss denoiser.

The network architecture and parameters come from the authors' TensorFlow 1.x
implementation of "Speech Denoising with Deep Feature Losses".  Only the
speech-enhancement network is needed at inference time; the feature-loss
network was used to train it and is not part of the deployed forward pass.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import signal
from torch import nn


OFFICIAL_SAMPLE_RATE = 16_000
OFFICIAL_COMMIT = "32bfcba7a153ef217fda0290ccda0e68742ea353"
OFFICIAL_REPOSITORY = (
    "https://github.com/francoisgermain/"
    "SpeechDenoisingWithDeepFeatureLosses"
)
DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "models" / "dfl_senet_official.npz"


@dataclass(frozen=True)
class DFLConfig:
    """Numerical settings fixed by the official DFL inference graph."""

    model_sample_rate: int = OFFICIAL_SAMPLE_RATE
    batch_norm_epsilon: float = 1e-3
    leaky_relu_slope: float = 0.2
    clip_output: bool = True

    def __post_init__(self) -> None:
        if self.model_sample_rate != OFFICIAL_SAMPLE_RATE:
            raise ValueError(
                f"The official DFL checkpoint requires {OFFICIAL_SAMPLE_RATE} Hz"
            )
        if self.batch_norm_epsilon <= 0.0:
            raise ValueError("batch_norm_epsilon must be positive")
        if not 0.0 <= self.leaky_relu_slope < 1.0:
            raise ValueError("leaky_relu_slope must be in [0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AdaptiveBatchNorm(nn.Module):
    """The authors' ``w0*x + w1*BatchNorm(x)`` normalization layer.

    The original inference script builds ``tf.contrib.slim.batch_norm`` with
    its training-mode default.  Consequently each input utterance supplies
    its own temporal mean and variance; no moving statistics are restored by
    the official checkpoint.
    """

    def __init__(self, channels: int, epsilon: float) -> None:
        super().__init__()
        self.epsilon = float(epsilon)
        self.register_buffer("w0", torch.ones((), dtype=torch.float32))
        self.register_buffer("w1", torch.zeros((), dtype=torch.float32))
        self.register_buffer("beta", torch.zeros(channels, dtype=torch.float32))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4:
            raise ValueError(f"adaptive batch norm expects rank 4, got {inputs.shape}")
        mean = inputs.mean(dim=(0, 2, 3), keepdim=True)
        variance = ((inputs - mean) ** 2).mean(dim=(0, 2, 3), keepdim=True)
        normalized = (inputs - mean) * torch.rsqrt(variance + self.epsilon)
        normalized = normalized + self.beta.view(1, -1, 1, 1)
        return self.w0 * inputs + self.w1 * normalized


class DFLConvBlock(nn.Module):
    """One SAME-padded dilated convolution, adaptive norm, and leaky ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilation: int,
        config: DFLConfig,
    ) -> None:
        super().__init__()
        self.dilation = int(dilation)
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(1, 3),
            padding=(0, 1),
            bias=False,
        )
        self.norm = AdaptiveBatchNorm(out_channels, config.batch_norm_epsilon)
        self.activation = nn.LeakyReLU(config.leaky_relu_slope)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3:
            raise ValueError(f"DFL block expects [batch, channels, time], got {inputs.shape}")
        batch, channels, sample_count = inputs.shape
        pad_elements = (-sample_count) % self.dilation
        padded = nn.functional.pad(inputs, (0, pad_elements))
        block_count = padded.shape[-1] // self.dilation
        # Match the official TF1 graph exactly: reshape contiguous time into
        # [block, phase], transpose phase to the spatial-height dimension,
        # convolve along blocks, normalize before discarding padded samples.
        interlaced = padded.reshape(
            batch, channels, block_count, self.dilation
        ).permute(0, 1, 3, 2)
        processed = self.activation(self.norm(self.conv(interlaced)))
        collapsed = processed.permute(0, 1, 3, 2).reshape(
            batch, processed.shape[1], -1
        )
        return collapsed[:, :, :sample_count]


class DFLSENet(nn.Module):
    """Official 13-layer, 64-channel DFL speech-enhancement network."""

    def __init__(self, config: DFLConfig | None = None) -> None:
        super().__init__()
        self.config = config or DFLConfig()
        blocks: list[DFLConvBlock] = []
        for layer_index in range(13):
            blocks.append(
                DFLConvBlock(
                    1 if layer_index == 0 else 64,
                    64,
                    1 if layer_index == 0 else 2**layer_index,
                    self.config,
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.final_block = DFLConvBlock(64, 64, 1, self.config)
        self.output = nn.Conv2d(64, 1, kernel_size=(1, 1), bias=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        current = inputs
        for block in self.blocks:
            current = block(current)
        current = self.final_block(current)
        return self.output(current.unsqueeze(2)).squeeze(2)


def resolve_device(requested: str) -> torch.device:
    """Resolve ``auto`` or validate an explicitly requested torch device."""

    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"CUDA device requested but CUDA is unavailable: {requested}")
    if device.type == "cuda":
        index = 0 if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(
                f"CUDA device index {index} is unavailable; count={torch.cuda.device_count()}"
            )
    return device


def _copy_array(target: torch.Tensor, array: np.ndarray, name: str) -> None:
    value = torch.from_numpy(np.asarray(array, dtype=np.float32).copy())
    if tuple(value.shape) != tuple(target.shape):
        raise ValueError(
            f"Invalid shape for {name}: expected {tuple(target.shape)}, "
            f"got {tuple(value.shape)}"
        )
    target.copy_(value)


def _load_block(block: DFLConvBlock, arrays: Any, prefix: str) -> None:
    required = (
        f"{prefix}_weight",
        f"{prefix}_w0",
        f"{prefix}_w1",
        f"{prefix}_beta",
    )
    missing = [name for name in required if name not in arrays]
    if missing:
        raise ValueError(f"Missing DFL arrays: {missing}")
    with torch.no_grad():
        _copy_array(block.conv.weight, arrays[required[0]], required[0])
        _copy_array(block.norm.w0, arrays[required[1]], required[1])
        _copy_array(block.norm.w1, arrays[required[2]], required[2])
        _copy_array(block.norm.beta, arrays[required[3]], required[3])


def load_dfl_model(
    weights_path: Path | str = DEFAULT_WEIGHTS,
    device: str = "auto",
    config: DFLConfig | None = None,
) -> tuple[DFLSENet, torch.device]:
    """Load converted official weights and return an inference-only model."""

    path = Path(weights_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"DFL weights not found: {path}")
    cfg = config or DFLConfig()
    model = DFLSENet(cfg)
    with np.load(path, allow_pickle=False) as arrays:
        for layer_index, block in enumerate(model.blocks):
            _load_block(block, arrays, f"se_conv_{layer_index}")
        _load_block(model.final_block, arrays, "se_conv_last")
        for name in ("se_fc_last_weight", "se_fc_last_bias"):
            if name not in arrays:
                raise ValueError(f"Missing DFL array: {name}")
        with torch.no_grad():
            _copy_array(model.output.weight, arrays["se_fc_last_weight"], "se_fc_last_weight")
            _copy_array(model.output.bias, arrays["se_fc_last_bias"], "se_fc_last_bias")

    selected_device = resolve_device(device)
    model.requires_grad_(False)
    model.eval().to(selected_device)
    return model, selected_device


def _resample_exact(
    audio: np.ndarray,
    source_rate: int,
    target_rate: int,
    target_length: int | None = None,
) -> np.ndarray:
    if source_rate == target_rate:
        result = np.asarray(audio, dtype=np.float32).copy()
    else:
        divisor = int(np.gcd(source_rate, target_rate))
        result = signal.resample_poly(
            np.asarray(audio, dtype=np.float64),
            target_rate // divisor,
            source_rate // divisor,
        ).astype(np.float32)
    if target_length is not None:
        if result.size < target_length:
            result = np.pad(result, (0, target_length - result.size))
        result = result[:target_length]
    return np.asarray(result, dtype=np.float32)


def enhance_audio(
    audio: np.ndarray,
    sample_rate: int,
    model: DFLSENet,
    device: torch.device,
    config: DFLConfig | None = None,
) -> np.ndarray:
    """Denoise one mono waveform while preserving rate and exact length."""

    cfg = config or model.config
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError(f"audio must be one-dimensional, got shape {samples.shape}")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not np.all(np.isfinite(samples)):
        raise ValueError("audio contains NaN or infinite samples")
    if samples.size == 0:
        return samples.copy()

    original_length = int(samples.size)
    model_input = _resample_exact(samples, sample_rate, cfg.model_sample_rate)
    tensor = torch.from_numpy(model_input).view(1, 1, -1).to(device)
    with torch.inference_mode():
        output = model(tensor).squeeze(0).squeeze(0).detach().cpu().numpy()
    enhanced = _resample_exact(
        output,
        cfg.model_sample_rate,
        sample_rate,
        target_length=original_length,
    )
    if cfg.clip_output:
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
        "clipped_fraction": float(
            np.mean(np.abs(samples) >= (1.0 - 1.0 / 32768.0))
        ),
    }
