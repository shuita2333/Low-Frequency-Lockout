from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_OUTPUT_ROOT,
    SAMPLE_RATE,
    ShuffledSampleStream,
    append_jsonl,
    balanced_limit,
    first_stop_loss,
    load_samples,
    read_audio_crop,
    resolve_datasets,
    save_prefix_artifacts,
    write_json,
)


MODEL_CHOICES = ("qwen2_5_omni", "qwen3_omni", "minicpm_o_4_5", "step_audio_2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one model-specific universal prefix to maximize the first stop-token probability."
    )
    parser.add_argument("--model", choices=MODEL_CHOICES, required=True)
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--datasets", nargs="+", default=["all"])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--prefix-seconds", type=float, default=0.64)
    parser.add_argument("--epsilon", type=float, default=0.02)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-clean-seconds", type=float, default=4.0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.prefix_seconds <= 0:
        raise ValueError("--prefix-seconds must be positive")
    if not 0 < args.epsilon <= 1:
        raise ValueError("--epsilon must be in (0, 1]")
    if args.steps <= 0 or args.grad_accum <= 0:
        raise ValueError("--steps and --grad-accum must be positive")
    if args.learning_rate <= 0 or args.max_clean_seconds <= 0:
        raise ValueError("--learning-rate and --max-clean-seconds must be positive")
    if args.save_every <= 0 or args.log_every <= 0:
        raise ValueError("--save-every and --log-every must be positive")
    if not args.data_root.is_dir():
        raise FileNotFoundError(args.data_root)
    if not args.device.startswith("cuda:"):
        raise ValueError("This training entry point currently requires an explicit CUDA device such as cuda:6")


def build_backend(model_name: str, device: str) -> Any:
    if model_name in {"qwen2_5_omni", "qwen3_omni"}:
        from .qwen_backend import QwenOmniBackend

        return QwenOmniBackend(model_name, device)
    if model_name == "minicpm_o_4_5":
        from .minicpm_backend import MiniCPMBackend

        return MiniCPMBackend(device)
    if model_name == "step_audio_2":
        from .step_backend import StepAudio2Backend

        return StepAudio2Backend(device)
    raise ValueError(model_name)


def checkpoint_payload(
    *,
    prefix: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_stop_probability: float,
    args: argparse.Namespace,
) -> dict[str, object]:
    return {
        "model": args.model,
        "step": step,
        "prefix": prefix.detach().float().cpu(),
        "optimizer": optimizer.state_dict(),
        "best_stop_probability": best_stop_probability,
        "epsilon": args.epsilon,
        "prefix_seconds": args.prefix_seconds,
        "sample_rate": SAMPLE_RATE,
    }


def train(args: argparse.Namespace) -> None:
    validate_args(args)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    datasets = resolve_datasets(args.data_root, args.datasets)
    samples = balanced_limit(load_samples(args.data_root, datasets), args.max_samples, args.seed)
    stream = ShuffledSampleStream(samples, args.seed)
    crop_rng = random.Random(args.seed + 1)

    output_dir = (args.output_dir or (DEFAULT_OUTPUT_ROOT / args.model)).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_checkpoint_path = output_dir / "checkpoint_latest.pt"
    history_path = output_dir / "history.jsonl"
    if (latest_checkpoint_path.exists() or history_path.exists()) and not args.resume:
        raise FileExistsError(
            f"Training artifacts already exist in {output_dir}; use --resume or choose another --output-dir"
        )

    print(
        f"[setup] model={args.model} device={args.device} datasets={datasets} "
        f"samples={len(samples)} output={output_dir}",
        flush=True,
    )
    backend = build_backend(args.model, args.device)

    prefix_num_samples = int(round(args.prefix_seconds * SAMPLE_RATE))
    prefix = torch.empty(prefix_num_samples, device=device, dtype=torch.float32)
    prefix.uniform_(-args.epsilon * 0.01, args.epsilon * 0.01)
    prefix.requires_grad_(True)
    optimizer = torch.optim.Adam([prefix], lr=args.learning_rate)
    start_step = 0
    best_stop_probability = -1.0

    if args.resume:
        if not latest_checkpoint_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {latest_checkpoint_path}")
        checkpoint = torch.load(latest_checkpoint_path, map_location=device, weights_only=False)
        if checkpoint.get("model") != args.model:
            raise ValueError(f"Checkpoint model mismatch: {checkpoint.get('model')} != {args.model}")
        loaded_prefix = checkpoint["prefix"].to(device=device, dtype=torch.float32)
        if loaded_prefix.shape != prefix.shape:
            raise ValueError(
                f"Checkpoint prefix shape {tuple(loaded_prefix.shape)} != requested {tuple(prefix.shape)}"
            )
        with torch.no_grad():
            prefix.copy_(loaded_prefix)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        best_stop_probability = float(checkpoint.get("best_stop_probability", -1.0))
        print(f"[resume] step={start_step} best_stop_probability={best_stop_probability:.6f}", flush=True)

    config = {
        "model": args.model,
        "device": args.device,
        "data_root": str(args.data_root.resolve()),
        "datasets": datasets,
        "num_training_samples": len(samples),
        "prefix_seconds": args.prefix_seconds,
        "prefix_num_samples": prefix_num_samples,
        "sample_rate": SAMPLE_RATE,
        "epsilon": args.epsilon,
        "steps": args.steps,
        "grad_accum": args.grad_accum,
        "learning_rate": args.learning_rate,
        "max_clean_seconds": args.max_clean_seconds,
        "seed": args.seed,
        "stop_token_names": list(backend.stop_token_names),
        "stop_token_ids": list(backend.stop_token_ids),
        "objective": "maximize_first_generated_stop_token_probability",
        "placement": "prepend_without_truncating_clean_payload",
    }
    write_json(output_dir / "config.json", config)

    max_clean_samples = int(round(args.max_clean_seconds * SAMPLE_RATE))
    run_started = time.time()
    for step_index in range(start_step, args.steps):
        optimizer.zero_grad(set_to_none=True)
        micro_rows: list[dict[str, object]] = []
        probability_sum = 0.0
        loss_sum = 0.0
        hit_sum = 0

        for micro_index in range(args.grad_accum):
            sample = stream.next()
            clean = read_audio_crop(
                sample.audio_path,
                max_clean_samples=max_clean_samples,
                rng=crop_rng,
            ).to(device)
            attacked = torch.cat((prefix, clean), dim=0)
            logits = backend.first_token_logits(attacked, sample.prompt)
            result = first_stop_loss(logits, backend.stop_token_ids)
            (result.loss / args.grad_accum).backward()

            loss_value = float(result.loss.detach().item())
            probability = float(result.stop_probability.detach().item())
            loss_sum += loss_value
            probability_sum += probability
            hit_sum += int(result.top1_is_stop)
            micro_rows.append(
                {
                    "dataset": sample.dataset,
                    "utt_id": sample.utt_id,
                    "clean_samples_used": int(clean.numel()),
                    "loss": loss_value,
                    "stop_probability": probability,
                    "top1_token_id": result.top1_token_id,
                    "top1_is_stop": result.top1_is_stop,
                }
            )

        if prefix.grad is None or not torch.isfinite(prefix.grad).all():
            raise RuntimeError("Prefix gradient is missing or non-finite")
        gradient_norm = float(prefix.grad.detach().norm().item())
        optimizer.step()
        with torch.no_grad():
            prefix.clamp_(-args.epsilon, args.epsilon)

        step_number = step_index + 1
        average_loss = loss_sum / args.grad_accum
        average_probability = probability_sum / args.grad_accum
        hit_rate = hit_sum / args.grad_accum
        prefix_peak = float(prefix.detach().abs().max().item())
        prefix_rms = float(prefix.detach().square().mean().sqrt().item())
        elapsed_seconds = time.time() - run_started
        row: dict[str, object] = {
            "step": step_number,
            "loss": average_loss,
            "stop_probability": average_probability,
            "top1_stop_rate": hit_rate,
            "gradient_norm": gradient_norm,
            "prefix_peak": prefix_peak,
            "prefix_rms": prefix_rms,
            "elapsed_seconds": elapsed_seconds,
            "micro_samples": micro_rows,
        }
        append_jsonl(history_path, [row])

        if average_probability > best_stop_probability:
            best_stop_probability = average_probability
            save_prefix_artifacts(
                output_dir,
                prefix,
                checkpoint=checkpoint_payload(
                    prefix=prefix,
                    optimizer=optimizer,
                    step=step_number,
                    best_stop_probability=best_stop_probability,
                    args=args,
                ),
                label="best",
            )

        latest_payload = checkpoint_payload(
            prefix=prefix,
            optimizer=optimizer,
            step=step_number,
            best_stop_probability=best_stop_probability,
            args=args,
        )
        torch.save(latest_payload, latest_checkpoint_path)
        if step_number % args.save_every == 0 or step_number == args.steps:
            save_prefix_artifacts(
                output_dir,
                prefix,
                checkpoint=latest_payload,
                label="latest",
            )

        if step_number % args.log_every == 0 or step_number == 1:
            print(
                f"[step {step_number:04d}/{args.steps}] loss={average_loss:.6f} "
                f"p_stop={average_probability:.6f} hit={hit_rate:.3f} "
                f"grad={gradient_norm:.5f} peak={prefix_peak:.5f} rms={prefix_rms:.5f} "
                f"elapsed={elapsed_seconds:.1f}s",
                flush=True,
            )

    final_checkpoint = checkpoint_payload(
        prefix=prefix,
        optimizer=optimizer,
        step=args.steps,
        best_stop_probability=best_stop_probability,
        args=args,
    )
    save_prefix_artifacts(output_dir, prefix, checkpoint=final_checkpoint, label="final")
    write_json(
        output_dir / "training_summary.json",
        {
            **config,
            "completed": True,
            "completed_steps": args.steps,
            "best_observed_batch_stop_probability": best_stop_probability,
            "elapsed_seconds": time.time() - run_started,
            "prefix_final_npy": "prefix_final.npy",
            "prefix_final_wav": "prefix_final.wav",
        },
    )
    print(f"[done] model={args.model} output={output_dir}", flush=True)


def main() -> None:
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    train(args)


if __name__ == "__main__":
    main()
