"""Unit tests for deterministic low-frequency suppression."""

from __future__ import annotations

import unittest

import numpy as np

from lf_suppression import (
    LFSuppressionConfig,
    band_energy_fraction,
    suppress_low_frequencies,
)


class LFSuppressionTest(unittest.TestCase):
    def test_zeroes_bins_through_20_hz_and_preserves_higher_bins(self) -> None:
        sample_rate = 16000
        duration_s = 2.0
        time_axis = np.arange(int(sample_rate * duration_s)) / sample_rate
        audio = (
            0.20 * np.sin(2.0 * np.pi * 5.0 * time_axis)
            + 0.20 * np.sin(2.0 * np.pi * 20.0 * time_axis)
            + 0.10 * np.sin(2.0 * np.pi * 21.0 * time_axis)
            + 0.05 * np.sin(2.0 * np.pi * 440.0 * time_axis)
        ).astype(np.float32)
        filtered = suppress_low_frequencies(audio, sample_rate)
        frequencies = np.fft.rfftfreq(audio.size, d=1.0 / sample_rate)
        before = np.abs(np.fft.rfft(audio))
        after = np.abs(np.fft.rfft(filtered))
        for frequency in (5.0, 20.0):
            index = int(np.argmin(np.abs(frequencies - frequency)))
            self.assertLess(after[index], before[index] * 1e-5)
        for frequency in (21.0, 440.0):
            index = int(np.argmin(np.abs(frequencies - frequency)))
            self.assertAlmostEqual(after[index] / before[index], 1.0, places=5)

    def test_low_band_energy_is_numerically_zero(self) -> None:
        sample_rate = 16000
        time_axis = np.arange(sample_rate) / sample_rate
        audio = (
            0.3 * np.sin(2.0 * np.pi * 10.0 * time_axis)
            + 0.1 * np.sin(2.0 * np.pi * 200.0 * time_axis)
        ).astype(np.float32)
        filtered = suppress_low_frequencies(audio, sample_rate)
        self.assertGreater(band_energy_fraction(audio, sample_rate, 20.0), 0.8)
        self.assertLess(band_energy_fraction(filtered, sample_rate, 20.0), 1e-12)

    def test_preserves_shape_dtype_and_finite_values(self) -> None:
        generator = np.random.default_rng(9)
        audio = generator.normal(0.0, 0.05, 16001).astype(np.float32)
        filtered = suppress_low_frequencies(audio, 16000)
        self.assertEqual(filtered.shape, audio.shape)
        self.assertEqual(filtered.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(filtered)))
        self.assertLessEqual(float(np.max(np.abs(filtered))), 1.0)

    def test_constant_signal_is_removed(self) -> None:
        audio = np.full(1000, 0.25, dtype=np.float32)
        filtered = suppress_low_frequencies(audio, 16000)
        self.assertLess(float(np.max(np.abs(filtered))), 1e-7)

    def test_rejects_invalid_cutoff(self) -> None:
        with self.assertRaises(ValueError):
            LFSuppressionConfig(cutoff_hz=-1.0)
        with self.assertRaises(ValueError):
            suppress_low_frequencies(np.zeros(100), 16000, LFSuppressionConfig(8000.0))

    def test_rejects_nonfinite_audio(self) -> None:
        with self.assertRaises(ValueError):
            suppress_low_frequencies(np.array([0.0, np.nan]), 16000)


if __name__ == "__main__":
    unittest.main()

