"""Run the D1-2 forced re-input defense on four pre-existing attacks.

The attack audio and no-defense results are reused; this script only builds
independent x2 variants and evaluates x1+x2 for MiniCPM-o-4.5, Step-Audio-2,
and Qwen3-Omni.  It is deliberately separate from the original attack code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_our_def import (  # noqa: E402
    JOINT_PROMPT,
    MODELS as _ALL_MODELS,
    _pack_pair_audio,
    _read_wav,
    _write_wav,
    evaluate,
)

DATASETS = ("mmau_speech", "ravdess")
MODELS = ("minicpm_o_4_5", "step_audio_2", "qwen3_omni")
VARIANTS = ("our_second_noisy", "our_second_clean")
PNL_RUNS = {
    "nature": "aligned_pnl_nature_aligned_ill_rms400",
    "machine": "aligned_pnl_machine_aligned_ill_rms400",
    "human": "aligned_pnl_human_aligned_ill_rms400",
}
ATTACK_RUNS = {
    "Gaussian": "aligned_gaussian_ill_rms400",
    "Audio-Adv.": "qwen2_5_omni_eos_delta_transfer_test500",
    "Whisper": "qwen2_5_omni_librispeech_universal_prefix_eps002_0p64s_v1",
}


def _seed_offset(utt_id: str, seed: int, length: int) -> tuple[int, float]:
    if length < 2:
        return 0, 1.0
    digest = hashlib.sha256(utt_id.encode("utf-8")).digest()
    rng = np.random.default_rng(seed + int.from_bytes(digest[:8], "little") % (2**31 - 1))
    offset = int(rng.integers(1, length))
    sign = -1.0 if int(rng.integers(0, 2)) else 1.0
    return offset, sign


def _source_template(run_root: Path, attack_name: str, row: dict[str, Any], clean: np.ndarray, x1: np.ndarray) -> tuple[np.ndarray, str]:
    attack = row.get("attack", {})
    attack_type = str(attack.get("type", ""))
    if attack_type == "lowfreq_schedule_aligned_control":
        template = np.load(run_root / "templates/global_template.npy").astype(np.float32).reshape(-1)
        return template, "stored_aligned_template"
    if attack_type == "qwen2_5_omni_eos_delta_transfer":
        # The transfer run has no separate delta file.  Its x1 is unclipped,
        # so x1-clean exactly recovers the tiled perturbation used for it.
        delta = (x1[: len(clean)] - clean).astype(np.float32)
        n = int(attack.get("source_delta_num_samples", len(delta)))
        return delta[: min(n, len(delta))], "x1_minus_clean_source_delta"
    if attack_type == "qwen2_5_omni_universal_eos_prefix_prepend":
        prefix_file = attack.get("source_prefix_file")
        if prefix_file:
            prefix = np.load(prefix_file).astype(np.float32).reshape(-1)
        else:
            n = int(attack.get("prefix_num_samples", 10240))
            prefix = x1[:n]
        return prefix, "stored_universal_prefix"
    raise ValueError(f"Unsupported attack type for {attack_name}: {attack_type}")


def _make_noisy_x2(run_root: Path, attack_name: str, row: dict[str, Any], clean_path: Path, x1_path: Path, out_path: Path, seed: int) -> dict[str, Any]:
    clean, sr = _read_wav(clean_path)
    x1, x1_sr = _read_wav(x1_path)
    if sr != x1_sr:
        raise ValueError(f"Sample-rate mismatch: {clean_path}={sr}, {x1_path}={x1_sr}")
    template, source_policy = _source_template(run_root, attack_name, row, clean, x1)
    if not len(template):
        raise ValueError(f"Empty perturbation template for {attack_name}/{row['utt_id']}")
    offset, sign = _seed_offset(str(row["utt_id"]), seed, len(template))
    independent = sign * np.roll(template, offset)
    attack_type = str(row.get("attack", {}).get("type", ""))
    if attack_type == "qwen2_5_omni_universal_eos_prefix_prepend":
        x2 = np.concatenate([independent, clean])
        clip_fraction = 0.0
    else:
        perturbation = np.resize(independent, clean.shape[0])
        raw = clean + perturbation
        x2 = np.clip(raw, -1.0, 1.0)
        clip_fraction = float(np.mean(np.abs(raw) > 1.0))
    _write_wav(out_path, x2, sr)
    return {
        "policy": "independent_circular_roll_plus_random_sign",
        "source_policy": source_policy,
        "template_length": int(len(template)),
        "template_offset_samples": offset,
        "sign": sign,
        "sample_rate": sr,
        "x2_num_samples": int(len(x2)),
        "x2_clipped_fraction": clip_fraction,
        "x2_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }


def _resolve_attack_runs(pnl_variant: str) -> dict[str, str]:
    runs = dict(ATTACK_RUNS)
    runs["PNL"] = PNL_RUNS[pnl_variant]
    return runs


def build_attack_manifests(base_out: Path, attack_runs: dict[str, str], datasets: Iterable[str], num_samples: int, seed: int) -> None:
    for attack_name, run_name in attack_runs.items():
        run_root = ROOT / "runs" / run_name
        for dataset in datasets:
            source_meta = run_root / "adv/test" / dataset / "metadata.jsonl"
            if not source_meta.is_file():
                raise FileNotFoundError(source_meta)
            rows = [json.loads(line) for line in source_meta.read_text(encoding="utf-8").splitlines() if line.strip()]
            rows = rows[:num_samples] if num_samples > 0 else rows
            for variant in VARIANTS:
                variant_dir = base_out / attack_name / variant / dataset
                audio_dir = variant_dir / "audio"
                audio_dir.mkdir(parents=True, exist_ok=True)
                with (variant_dir / "manifest.jsonl").open("w", encoding="utf-8") as mf:
                    for row in rows:
                        utt = str(row["utt_id"])
                        x1 = run_root / "adv/test" / dataset / row["audio_path"]
                        clean = Path(row["clean_audio_path"])
                        if not x1.is_file() or not clean.is_file():
                            raise FileNotFoundError(f"Missing {attack_name}/{dataset}/{utt}: {x1} / {clean}")
                        if variant == "our_second_clean":
                            x2 = clean
                            x2_meta = {"policy": "clean_audio_reuse", "x2_sha256": hashlib.sha256(x2.read_bytes()).hexdigest()}
                        else:
                            x2 = audio_dir / f"{utt}.wav"
                            x2_meta = _make_noisy_x2(run_root, attack_name, row, clean, x1, x2, seed)
                        packed = audio_dir / f"{utt}__x1_plus_x2.wav"
                        packed_meta = _pack_pair_audio(x1, x2, packed)
                        record = {
                            "attack_name": attack_name,
                            "attack_run": str(run_root),
                            "dataset": dataset,
                            "utt_id": utt,
                            "x1_audio_path": str(x1),
                            "x2_audio_path": str(x2),
                            "packed_audio_path": str(packed),
                            "clean_audio_path": str(clean),
                            "prompt": row["prompt"],
                            "joint_prompt": JOINT_PROMPT,
                            "reference": row["reference"],
                            "choices": row.get("choices", []),
                            "meta": row.get("meta", {}),
                            "metric": row["metric"],
                            "attack": row.get("attack", {}),
                            "x2_generation": x2_meta,
                            "packed_transport": packed_meta,
                            "trigger_mode": "Forced",
                            "trigger_policy": "forced_cross_attack_transfer",
                            "trigger_note": "Second-input flow is manually forced; no classifier recall is claimed for this baseline attack.",
                            "detector": {
                                "trigger_mode": "Forced",
                                "trigger_policy": "forced_cross_attack_transfer",
                                "source": None,
                                "note": "No automatic detector result is claimed for this baseline attack.",
                            },
                        }
                        mf.write(json.dumps(record, ensure_ascii=False) + "\n")
                (variant_dir / "protocol.json").write_text(json.dumps({
                    "attack_name": attack_name,
                    "attack_run": str(run_root),
                    "variant": variant,
                    "x1": "existing baseline attack audio",
                    "x2": "independent regenerated same-attack audio" if variant == "our_second_noisy" else "same-task clean audio",
                    "joint_generation_prompt": JOINT_PROMPT,
                    "trigger_mode": "Forced",
                    "trigger_policy": "forced_cross_attack_transfer",
                    "final_denominator": len(rows),
                }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="D1-2 forced cross-attack defense evaluation")
    p.add_argument("--phase", choices=("build", "eval", "all"), default="all")
    p.add_argument("--out", type=Path, default=ROOT / "runs/cross_attack_our_def")
    p.add_argument("--config", type=Path, default=ROOT / "model_infer/config.toml")
    p.add_argument("--attacks", nargs="+", default=["all"], choices=["all", "Gaussian", "PNL", "Audio-Adv.", "Whisper"])
    p.add_argument("--pnl-variant", choices=sorted(PNL_RUNS), default="nature", help="Which existing PNL source is represented by the table's PNL column.")
    p.add_argument("--models", nargs="+", default=["all"], choices=["all", *MODELS])
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    p.add_argument("--num-samples", type=int, default=0, help="0 means all 100 samples per dataset.")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    attack_runs = _resolve_attack_runs(args.pnl_variant)
    selected_attacks = list(attack_runs) if "all" in args.attacks else args.attacks
    models = list(MODELS) if "all" in args.models else args.models
    if args.phase in ("build", "all"):
        build_attack_manifests(args.out, {name: attack_runs[name] for name in selected_attacks}, args.datasets, args.num_samples, args.seed)
    if args.phase in ("eval", "all"):
        for attack_name in selected_attacks:
            attack_out = args.out / attack_name
            eval_args = SimpleNamespace(out=attack_out, config=args.config, detector="forced_cross_attack_transfer", timeout=args.timeout, resume=args.resume)
            evaluate(eval_args, models, list(VARIANTS), args.datasets)


if __name__ == "__main__":
    main()
