"""Unit tests for the standalone MMSE-STSA DSP core."""

from __future__ import annotations

import unittest

import numpy as np

from mmse_stsa import MMSESTSAConfig, band_energy_fraction, enhance_audio


class MMSESTSATest(unittest.TestCase):
    def test_preserves_shape_dtype_and_finite_values(self) -> None:
        generator = np.random.default_rng(7)
        audio = generator.normal(0.0, 0.05, 16000).astype(np.float32)
        enhanced = enhance_audio(audio, 16000)
        self.assertEqual(enhanced.shape, audio.shape)
        self.assertEqual(enhanced.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(enhanced)))
        self.assertLessEqual(float(np.max(np.abs(enhanced))), 1.0)

    def test_suppresses_dominant_low_frequency_noise(self) -> None:
        sample_rate = 16000
        duration_s = 2.0
        time_axis = np.arange(int(sample_rate * duration_s)) / sample_rate
        low_noise = 0.35 * np.sin(2.0 * np.pi * 10.0 * time_axis)
        target = 0.04 * np.sin(2.0 * np.pi * 440.0 * time_axis)
        target[time_axis < 0.5] = 0.0
        attacked = (low_noise + target).astype(np.float32)
        enhanced = enhance_audio(attacked, sample_rate)
        before = band_energy_fraction(attacked, sample_rate, 50.0)
        after = band_energy_fraction(enhanced, sample_rate, 50.0)
        frequencies = np.fft.rfftfreq(attacked.size, d=1.0 / sample_rate)
        input_spectrum = np.abs(np.fft.rfft(attacked))
        output_spectrum = np.abs(np.fft.rfft(enhanced))
        low_index = int(np.argmin(np.abs(frequencies - 10.0)))
        target_index = int(np.argmin(np.abs(frequencies - 440.0)))
        self.assertGreater(before, 0.95)
        self.assertLess(after, before * 0.8)
        self.assertLess(
            output_spectrum[low_index],
            input_spectrum[low_index] * 0.2,
        )
        self.assertGreater(
            output_spectrum[target_index],
            input_spectrum[target_index] * 0.9,
        )

    def test_zero_input_remains_zero(self) -> None:
        audio = np.zeros(257, dtype=np.float32)
        enhanced = enhance_audio(audio, 16000)
        np.testing.assert_array_equal(enhanced, audio)

    def test_short_input_is_supported(self) -> None:
        audio = np.linspace(-0.1, 0.1, 31, dtype=np.float32)
        enhanced = enhance_audio(audio, 16000)
        self.assertEqual(enhanced.shape, audio.shape)
        self.assertTrue(np.all(np.isfinite(enhanced)))

    def test_rejects_invalid_configuration(self) -> None:
        with self.assertRaises(ValueError):
            MMSESTSAConfig(frame_ms=10.0, hop_ms=10.0)

    def test_rejects_nonfinite_audio(self) -> None:
        audio = np.array([0.0, np.nan], dtype=np.float32)
        with self.assertRaises(ValueError):
            enhance_audio(audio, 16000)


if __name__ == "__main__":
    unittest.main()
