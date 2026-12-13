"""Unit tests for MMSE-STSA batch-run safety helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from apply_defense import paths_overlap, safe_relative_path, select_rows


class ApplyDefenseTest(unittest.TestCase):
    def test_safe_relative_path_stays_inside_base(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            result = safe_relative_path(base, "audio/example.wav")
            self.assertEqual(result, base / "audio" / "example.wav")

    def test_safe_relative_path_rejects_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                safe_relative_path(Path(temporary), "../outside.wav")

    def test_paths_overlap_detects_both_nesting_directions(self) -> None:
        root = Path("/tmp/source-run")
        self.assertTrue(paths_overlap(root, root))
        self.assertTrue(paths_overlap(root, root / "nested"))
        self.assertTrue(paths_overlap(root / "nested", root))
        self.assertFalse(paths_overlap(root, Path("/tmp/output-run")))

    def test_select_rows_is_deterministic(self) -> None:
        rows = [{"index": index} for index in range(20)]
        first = select_rows(rows, count=5, seed=17)
        second = select_rows(rows, count=5, seed=17)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 5)


if __name__ == "__main__":
    unittest.main()

