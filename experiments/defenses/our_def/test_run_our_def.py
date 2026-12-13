import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import run_our_def as r


class JointPayloadTest(unittest.TestCase):
    def test_openai_payload_contains_two_audio_items(self):
        c = Mock()
        c.chat.completions.create.return_value.choices = [Mock(message=Mock(content="(A)"))]
        s = type("S", (), {"model_name": "m", "system_prompt": "sys", "max_tokens": 10, "temperature": 0.0})()
        with tempfile.TemporaryDirectory() as d:
            a = Path(d) / "a.wav"; b = Path(d) / "b.wav"
            a.write_bytes(b"RIFF-a"); b.write_bytes(b"RIFF-b")
            self.assertEqual(r._openai_multi(c, [a, b], "joint", s), "(A)")
        content = c.chat.completions.create.call_args.kwargs["messages"][-1]["content"]
        self.assertEqual(sum(x.get("type") == "input_audio" for x in content), 2)

    def test_detector_report_is_reused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "seed123.json"
            p.write_text(json.dumps({"protocol": {"threshold": 0.85}, "experiments": {"average_train": {"results": {"ravdess": {"tp": 100, "fn": 0}}}}}))
            got = r._detector_report(p, "ravdess")
            self.assertEqual(got["trigger_policy"], "aggregate_report_reuse")
            self.assertTrue(got["triggered"])


if __name__ == "__main__":
    unittest.main()
