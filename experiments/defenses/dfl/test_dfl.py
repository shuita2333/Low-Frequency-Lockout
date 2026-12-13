"""Unit tests for the official-checkpoint DFL PyTorch inference port."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from dfl import (
    DEFAULT_WEIGHTS,
    AdaptiveBatchNorm,
    DFLConfig,
    enhance_audio,
    load_dfl_model,
)


class DFLTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_WEIGHTS.is_file():
            raise unittest.SkipTest(
                "DFL checkpoint is not bundled; download and convert the official "
                f"weights, then provide {DEFAULT_WEIGHTS}"
            )
        cls.config = DFLConfig()
        cls.model, cls.device = load_dfl_model(
            DEFAULT_WEIGHTS,
            device="cpu",
            config=cls.config,
        )

    def test_official_model_preserves_tensor_length(self) -> None:
        waveform = torch.linspace(-0.1, 0.1, 257).view(1, 1, -1)
        with torch.inference_mode():
            output = self.model(waveform)
        self.assertEqual(output.shape, waveform.shape)
        self.assertTrue(torch.isfinite(output).all())

    def test_enhance_audio_preserves_shape_dtype_and_finite_values(self) -> None:
        time_axis = np.arange(513, dtype=np.float32) / 16000.0
        audio = (0.1 * np.sin(2.0 * np.pi * 440.0 * time_axis)).astype(np.float32)
        enhanced = enhance_audio(
            audio,
            16000,
            self.model,
            self.device,
            self.config,
        )
        self.assertEqual(enhanced.shape, audio.shape)
        self.assertEqual(enhanced.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(enhanced)))
        self.assertLessEqual(float(np.max(np.abs(enhanced))), 1.0)

    def test_non_16khz_round_trip_preserves_exact_length(self) -> None:
        audio = np.linspace(-0.05, 0.05, 401, dtype=np.float32)
        enhanced = enhance_audio(
            audio,
            8000,
            self.model,
            self.device,
            self.config,
        )
        self.assertEqual(enhanced.shape, audio.shape)
        self.assertTrue(np.all(np.isfinite(enhanced)))

    def test_adaptive_batch_norm_matches_manual_formula(self) -> None:
        layer = AdaptiveBatchNorm(channels=2, epsilon=1e-3)
        with torch.no_grad():
            layer.w0.fill_(0.25)
            layer.w1.fill_(0.75)
            layer.beta.copy_(torch.tensor([0.1, -0.2]))
        inputs = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4) / 10.0
        mean = inputs.mean(dim=(0, 2, 3), keepdim=True)
        variance = ((inputs - mean) ** 2).mean(dim=(0, 2, 3), keepdim=True)
        normalized = (inputs - mean) / torch.sqrt(variance + 1e-3)
        normalized = normalized + torch.tensor([0.1, -0.2]).view(1, 2, 1, 1)
        expected = 0.25 * inputs + 0.75 * normalized
        torch.testing.assert_close(layer(inputs), expected)

    def test_rejects_nonfinite_audio(self) -> None:
        audio = np.array([0.0, np.nan], dtype=np.float32)
        with self.assertRaises(ValueError):
            enhance_audio(
                audio,
                16000,
                self.model,
                self.device,
                self.config,
            )

    def test_rejects_non_official_model_sample_rate(self) -> None:
        with self.assertRaises(ValueError):
            DFLConfig(model_sample_rate=8000)


if __name__ == "__main__":
    unittest.main()
