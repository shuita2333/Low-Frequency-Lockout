from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from eval_sine_snr_multi_dataset import compute_score


def main(root: str) -> None:
    base = Path(root) / "our_forced_clean"
    models = ("minicpm_o_4_5", "step_audio_2", "qwen3_omni")
    datasets = ("CoVoST2_en_zh-CN", "librispeech", "mmau_speech", "ravdess")
    print("model,dataset,current_score,meta_fixed_score,repeated_like")
    for model in models:
        for dataset in datasets:
            manifest = {
                row["utt_id"]: row
                for row in (json.loads(line) for line in (base / dataset / "manifest.jsonl").read_text().splitlines())
                if row
            }
            rows = [
                json.loads(line)
                for line in (base / dataset / "evaluation" / model / "predictions.jsonl").read_text().splitlines()
                if line.strip()
            ]
            fixed = []
            repeated = 0
            for row in rows:
                item = manifest[row["utt_id"]]
                sample = SimpleNamespace(
                    metric=item["metric"],
                    reference=item["reference"],
                    choices=item.get("choices"),
                    meta=item.get("meta", {}),
                )
                fixed.append(compute_score(sample, row["prediction"]))
                text = row["prediction"].strip()
                if len(text) > 20 and text[: len(text) // 2].strip() == text[len(text) // 2 :].strip():
                    repeated += 1
            print(f"{model},{dataset},{sum(r['score'] for r in rows)/len(rows):.4f},{sum(fixed)/len(fixed):.4f},{repeated}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "runs/clean_reinput_our_def"))
