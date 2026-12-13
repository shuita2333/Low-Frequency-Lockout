import tempfile
import unittest
from pathlib import Path

import run_cross_attack_defense as c


class CrossAttackProtocolTest(unittest.TestCase):
    def test_attack_mapping_and_pnl_selection(self):
        runs = c._resolve_attack_runs("nature")
        self.assertEqual(runs["PNL"], c.PNL_RUNS["nature"])
        self.assertEqual(runs["Audio-Adv."], "qwen2_5_omni_eos_delta_transfer_test500")
        self.assertEqual(runs["Whisper"], "qwen2_5_omni_librispeech_universal_prefix_eps002_0p64s_v1")

    def test_seed_offset_is_reproducible(self):
        self.assertEqual(c._seed_offset("utt", 123, 1000), c._seed_offset("utt", 123, 1000))
        self.assertNotEqual(c._seed_offset("utt", 123, 1000), c._seed_offset("other", 123, 1000))


if __name__ == "__main__":
    unittest.main()
