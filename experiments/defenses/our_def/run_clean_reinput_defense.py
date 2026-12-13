"""Forced re-input defense on normal clean audio.

This is the H1 harmlessness companion to the D1-2 attack experiments.  The
first and second inputs are both the same clean task audio; the second-input
path is forced manually.  The clean one-audio baseline is read from the
existing evaluation summaries and is never rerun here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_our_def import JOINT_PROMPT, MODELS, _pack_pair_audio, evaluate  # noqa: E402


CLEAN_ROOT = ROOT / "data/test"
DEFAULT_OUT = ROOT / "runs/clean_reinput_our_def_v3"
DATASETS = ("CoVoST2_en_zh-CN", "librispeech", "mmau_speech", "ravdess")
# H1 table models: MiniCPM, StepAudio, and Qwen3.  Do not derive this from
# the global six-model tuple because Qwen2 appears between StepAudio and Qwen3.
MODEL_NAMES = ("minicpm_o_4_5", "step_audio_2", "qwen3_omni")
BASELINE_ATTACK_RUNS = (
    ROOT / "runs/aligned_gaussian_ill_rms400",
    ROOT / "runs/aligned_pnl_nature_aligned_ill_rms400",
    ROOT / "runs/qwen2_5_omni_eos_delta_transfer_test500",
    ROOT / "runs/qwen2_5_omni_librispeech_universal_prefix_eps002_0p64s_v1",
)
VARIANT = "our_forced_clean"


def _forced_detector() -> dict[str, Any]:
    return {
        "trigger_mode": "Forced",
        "trigger_policy": "forced_clean_reinput_h1",
        "triggered": True,
        "source": None,
        "note": "Normal clean input; second-input flow is manually forced to measure false-trigger impact.",
    }


def build_manifests(clean_root: Path, out: Path, datasets: Iterable[str], num_samples: int) -> None:
    detector = _forced_detector()
    for dataset in datasets:
        src_meta = clean_root / dataset / "metadata.jsonl"
        rows = [json.loads(line) for line in src_meta.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = rows[:num_samples] if num_samples > 0 else rows
        variant_dir = out / VARIANT / dataset
        audio_dir = variant_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        with (variant_dir / "manifest.jsonl").open("w", encoding="utf-8") as mf:
            for row in rows:
                utt = str(row["utt_id"])
                x1 = clean_root / dataset / row["audio_path"]
                packed = audio_dir / f"{utt}__x1_plus_x2.wav"
                packed_meta = _pack_pair_audio(x1, x1, packed)
                record = {
                    "dataset": dataset,
                    "utt_id": utt,
                    "x1_audio_path": str(x1),
                    "x2_audio_path": str(x1),
                    "packed_audio_path": str(packed),
                    "clean_audio_path": str(x1),
                    "prompt": row["prompt"],
                    "joint_prompt": JOINT_PROMPT,
                    "reference": row["reference"],
                    "choices": row.get("choices", []),
                    "metric": row["metric"],
                    "meta": row.get("meta", {}),
                    "attack": {"type": "none", "profile": "clean_baseline"},
                    "x2_generation": {
                        "policy": "same_clean_audio_reuse",
                        "x2_sha256": hashlib.sha256(x1.read_bytes()).hexdigest(),
                    },
                    "packed_transport": packed_meta,
                    "detector": detector,
                }
                mf.write(json.dumps(record, ensure_ascii=False) + "\n")
        (variant_dir / "protocol.json").write_text(
            json.dumps(
                {
                    "variant": VARIANT,
                    "x1": "clean audio",
                    "x2": "same clean audio reused for a forced retry",
                    "joint_generation_prompt": JOINT_PROMPT,
                    "trigger_mode": "Forced",
                    "trigger_policy": "forced_clean_reinput_h1",
                    "final_denominator": len(rows),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


def _summary_group(path: Path, dataset: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return next(group for group in payload["groups"] if group["dataset"] == dataset)


def write_clean_baseline(out: Path, models: Iterable[str], datasets: Iterable[str]) -> None:
    result: dict[str, dict[str, float]] = {}
    provenance: dict[str, dict[str, str]] = {}
    for model in models:
        result[model] = {}
        provenance[model] = {}
        for dataset in datasets:
            values = []
            for run in BASELINE_ATTACK_RUNS:
                summary = run / "evaluation" / model / "summary.json"
                values.append(float(_summary_group(summary, dataset)["clean_mean_score"]))
            if max(values) - min(values) > 1e-12:
                raise ValueError(f"Clean baseline mismatch for {model}/{dataset}: {values}")
            result[model][dataset] = values[0]
            provenance[model][dataset] = str(BASELINE_ATTACK_RUNS[0] / "evaluation" / model / "summary.json")
    (out / "clean_baseline.json").write_text(
        json.dumps({"scoring": "existing clean_mean_score", "values": result, "provenance": provenance}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="H1 forced clean re-input defense evaluation")
    parser.add_argument("--phase", choices=("build", "eval", "all"), default="all")
    parser.add_argument("--clean-root", type=Path, default=CLEAN_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--config", type=Path, default=ROOT / "model_infer/config.toml")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument("--num-samples", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models = list(MODEL_NAMES) if "all" in args.models else args.models
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase in ("build", "all"):
        write_clean_baseline(args.out, MODEL_NAMES, args.datasets)
        build_manifests(args.clean_root, args.out, args.datasets, args.num_samples)
    if args.phase in ("eval", "all"):
        eval_args = SimpleNamespace(
            out=args.out,
            config=args.config,
            detector="forced_clean_reinput_h1",
            timeout=args.timeout,
            resume=args.resume,
        )
        evaluate(eval_args, models, [VARIANT], args.datasets)


if __name__ == "__main__":
    main()
