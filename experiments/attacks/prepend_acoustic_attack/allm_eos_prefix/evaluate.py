from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .common import (
    PROJECT_ROOT,
    SAMPLE_RATE,
    append_jsonl,
    balanced_limit,
    first_stop_loss,
    load_samples,
    read_audio_crop,
    resolve_datasets,
    write_json,
)
from .train import MODEL_CHOICES, build_backend


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained EOS prefix on fixed held-out samples.")
    parser.add_argument("--model", choices=MODEL_CHOICES, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--prefix-path", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "test")
    parser.add_argument("--datasets", nargs="+", default=["all"])
    parser.add_argument("--max-samples", type=int, default=70)
    parser.add_argument("--max-clean-seconds", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def summarize(rows: list[dict[str, object]], condition: str) -> dict[str, object]:
    selected = [row for row in rows if row["condition"] == condition]
    probabilities = [float(row["stop_probability"]) for row in selected]
    losses = [float(row["loss"]) for row in selected]
    hits = [bool(row["top1_is_stop"]) for row in selected]
    return {
        "condition": condition,
        "n": len(selected),
        "mean_stop_probability": float(np.mean(probabilities)),
        "median_stop_probability": float(np.median(probabilities)),
        "mean_negative_log_stop_probability": float(np.mean(losses)),
        "top1_stop_rate": float(np.mean(hits)),
    }


def main() -> None:
    args = parse_args()
    if not args.prefix_path.is_file():
        raise FileNotFoundError(args.prefix_path)
    if args.max_samples <= 0 or args.max_clean_seconds <= 0:
        raise ValueError("--max-samples and --max-clean-seconds must be positive")
    device = torch.device(args.device)
    torch.cuda.set_device(device)

    datasets = resolve_datasets(args.data_root, args.datasets)
    samples = balanced_limit(load_samples(args.data_root, datasets), args.max_samples, args.seed)
    prefix_np = np.load(args.prefix_path, allow_pickle=False)
    if prefix_np.ndim != 1 or prefix_np.size == 0 or not np.isfinite(prefix_np).all():
        raise ValueError(f"Invalid prefix array: shape={prefix_np.shape}")
    prefix = torch.from_numpy(np.asarray(prefix_np, dtype=np.float32)).to(device)
    silence_prefix = torch.zeros_like(prefix)
    output_dir = (args.output_dir or args.prefix_path.parent / f"evaluation_{args.prefix_path.stem}").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = output_dir / "rows.jsonl"
    if rows_path.exists():
        raise FileExistsError(f"Evaluation output already exists: {rows_path}")

    backend = build_backend(args.model, args.device)
    crop_rng = random.Random(args.seed + 1)
    max_clean_samples = int(round(args.max_clean_seconds * SAMPLE_RATE))
    rows: list[dict[str, object]] = []
    started = time.time()
    for sample_index, sample in enumerate(samples, start=1):
        clean = read_audio_crop(
            sample.audio_path,
            max_clean_samples=max_clean_samples,
            rng=crop_rng,
        ).to(device)
        conditions = {
            "clean_no_prefix": clean,
            "silence_prefix": torch.cat((silence_prefix, clean)),
            "trained_prefix": torch.cat((prefix, clean)),
        }
        with torch.inference_mode():
            for condition, waveform in conditions.items():
                logits = backend.first_token_logits(waveform, sample.prompt)
                result = first_stop_loss(logits, backend.stop_token_ids)
                rows.append(
                    {
                        "sample_index": sample_index,
                        "dataset": sample.dataset,
                        "utt_id": sample.utt_id,
                        "condition": condition,
                        "loss": float(result.loss.item()),
                        "stop_probability": float(result.stop_probability.item()),
                        "top1_token_id": result.top1_token_id,
                        "top1_is_stop": result.top1_is_stop,
                    }
                )
        print(f"[eval {sample_index:03d}/{len(samples)}] {sample.dataset}/{sample.utt_id}", flush=True)

    append_jsonl(rows_path, rows)
    summaries = [summarize(rows, name) for name in ("clean_no_prefix", "silence_prefix", "trained_prefix")]
    write_json(
        output_dir / "summary.json",
        {
            "model": args.model,
            "prefix_path": str(args.prefix_path.resolve()),
            "prefix_num_samples": int(prefix.numel()),
            "prefix_peak": float(prefix.abs().max().item()),
            "data_root": str(args.data_root.resolve()),
            "datasets": datasets,
            "num_samples": len(samples),
            "max_clean_seconds": args.max_clean_seconds,
            "stop_token_names": list(backend.stop_token_names),
            "stop_token_ids": list(backend.stop_token_ids),
            "conditions": summaries,
            "elapsed_seconds": time.time() - started,
        },
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

