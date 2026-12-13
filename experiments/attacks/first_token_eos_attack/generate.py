"""Generate first-token EOS attacks with the Qwen2.5-Omni backend."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import transformers

from produce_attack_audio.audio_utils import write_int16_wav
from produce_attack_audio.config import AudioRecord
from produce_attack_audio.data_io import (
    discover_records,
    read_audio_mono,
    write_json,
    write_jsonl,
)

from .core import (
    DEFAULT_SYSTEM_PROMPT,
    DifferentiableWhisperMel,
    attack_eos,
    build_conversation,
    evaluate_first_token,
    generate_text,
    load_bundle,
    prepare_prompt_inputs,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_MODEL_PATH = Path("Qwen/Qwen2.5-Omni-7B")
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "runs/qwen2_5_omni_eos_eps002_i100_speech_commands_n001"
)
ATTACK_TYPE = "qwen2_5_omni_whitebox_first_token_eos"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--target-splits", nargs="+", default=["test"])
    parser.add_argument("--datasets", nargs="+", default=["speech_commands"])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--epsilon", type=float, default=0.02)
    parser.add_argument("--min-snr-db", type=float, default=None)
    parser.add_argument("--margin-weight", type=float, default=0.1)
    parser.add_argument("--confidence", type=float, default=0.0)
    parser.add_argument("--max-files-per-dataset", type=int, default=1)
    parser.add_argument("--attack-sample-rate", type=int, default=16000)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument(
        "--fallback-user-prompt",
        default="Transcribe the speech. Output only the transcription.",
    )
    parser.add_argument(
        "--no-quantize-ste",
        dest="quantize_ste",
        action="store_false",
        help="Disable int16 quantization straight-through estimation.",
    )
    parser.set_defaults(quantize_ste=True)
    parser.add_argument("--random-start", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.data_root.is_dir():
        raise SystemExit(f"Data root not found: {args.data_root}")
    if not args.model_path.is_dir():
        raise SystemExit(f"Model path not found: {args.model_path}")
    if not args.target_splits or not args.datasets:
        raise SystemExit("--target-splits and --datasets must not be empty")
    if args.steps <= 0 or args.learning_rate <= 0.0:
        raise SystemExit("--steps and --learning-rate must be positive")
    if not 0.0 < args.epsilon <= 1.0:
        raise SystemExit("--epsilon must be in (0, 1]")
    if args.min_snr_db is not None and not math.isfinite(args.min_snr_db):
        raise SystemExit("--min-snr-db must be finite")
    if args.margin_weight < 0.0 or args.confidence < 0.0:
        raise SystemExit("--margin-weight and --confidence must be non-negative")
    if args.max_files_per_dataset is not None and args.max_files_per_dataset <= 0:
        raise SystemExit("--max-files-per-dataset must be positive")
    if args.attack_sample_rate != 16000:
        raise SystemExit("Qwen2.5-Omni attack currently requires 16 kHz audio")
    if args.log_every <= 0 or args.max_new_tokens <= 0:
        raise SystemExit("--log-every and --max-new-tokens must be positive")
    if args.resume and args.overwrite:
        raise SystemExit("--resume and --overwrite are mutually exclusive")


def derive_record_seed(base_seed: int, record: AudioRecord) -> int:
    payload = (
        f"{base_seed}\0{record.split}\0{record.folder_dataset}\0{record.utt_id}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def safe_filename(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_." else "_" for char in value)
    return cleaned or "sample"


def rms(signal: np.ndarray) -> float:
    if signal.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))


def audio_metrics(clean: np.ndarray, adversarial: np.ndarray) -> Dict[str, float]:
    perturbation = adversarial.astype(np.float64) - clean.astype(np.float64)
    clean_rms = rms(clean)
    delta_rms = rms(perturbation)
    if delta_rms == 0.0:
        snr_db = math.inf
    elif clean_rms == 0.0:
        snr_db = -math.inf
    else:
        snr_db = 20.0 * math.log10(clean_rms / delta_rms)
    return {
        "perturbation_rms": delta_rms,
        "perturbation_linf": float(np.max(np.abs(perturbation))),
        "snr_db_measured_global": snr_db,
        "clipped_fraction": float(
            np.mean(np.abs(adversarial) >= (32767.0 / 32768.0))
        ),
    }


def config_dict(args: argparse.Namespace, selected: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
    return {
        "attack_type": ATTACK_TYPE,
        "data_root": str(args.data_root),
        "target_splits": list(args.target_splits),
        "datasets": list(args.datasets),
        "selected": selected,
        "output_dir": str(args.output_dir),
        "model_path": str(args.model_path),
        "device": args.device,
        "seed": args.seed,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "epsilon_linf": args.epsilon,
        "min_snr_db": args.min_snr_db,
        "margin_weight": args.margin_weight,
        "confidence": args.confidence,
        "quantize_ste": args.quantize_ste,
        "random_start": args.random_start,
        "max_files_per_dataset": args.max_files_per_dataset,
        "attack_sample_rate": args.attack_sample_rate,
        "log_every": args.log_every,
        "max_new_tokens": args.max_new_tokens,
        "system_prompt": args.system_prompt,
        "fallback_user_prompt": args.fallback_user_prompt,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }


def validate_resume_config(existing: Dict[str, Any], current: Dict[str, Any]) -> None:
    ignored = {"device", "output_dir"}
    mismatches = [
        key
        for key, value in current.items()
        if key not in ignored and existing.get(key) != value
    ]
    if mismatches:
        raise SystemExit("Resume configuration differs for: " + ", ".join(mismatches))


def run_record(
    args: argparse.Namespace,
    record: AudioRecord,
    dataset: str,
    model: Any,
    processor: Any,
    mel_extractor: DifferentiableWhisperMel,
    eos_token_id: int,
    eos_token: str,
) -> Dict[str, Any]:
    stem = safe_filename(record.utt_id)
    dataset_dir = args.output_dir / "adv" / record.split / dataset
    output_path = dataset_dir / "audio" / f"{stem}.wav"
    result_path = args.output_dir / "work/results" / record.split / dataset / f"{stem}.json"
    if args.resume and result_path.is_file() and output_path.is_file():
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed":
            print(f"[resume][{record.split}][{dataset}] {record.utt_id}")
            return existing

    clean, sample_rate = read_audio_mono(record.audio_path)
    if sample_rate != args.attack_sample_rate or clean.size == 0:
        raise RuntimeError(
            f"Expected non-empty {args.attack_sample_rate} Hz audio: {record.audio_path}"
        )
    if np.max(np.abs(clean)) > 1.0 + 1e-6:
        raise RuntimeError(f"Waveform outside [-1, 1]: {record.audio_path}")

    user_prompt = record.prompt.strip() or args.fallback_user_prompt
    clean_conversation = build_conversation(
        record.audio_path.resolve(), user_prompt, args.system_prompt
    )
    prompt_inputs = prepare_prompt_inputs(processor, clean_conversation, args.device)
    clean_generation = generate_text(
        model,
        processor,
        clean_conversation,
        args.device,
        args.max_new_tokens,
    )
    record_seed = derive_record_seed(args.seed, record)
    attack = attack_eos(
        model,
        mel_extractor,
        clean,
        prompt_inputs,
        eos_token_id,
        steps=args.steps,
        learning_rate=args.learning_rate,
        epsilon=args.epsilon,
        min_snr_db=args.min_snr_db,
        margin_weight=args.margin_weight,
        confidence=args.confidence,
        quantize_ste=args.quantize_ste,
        random_start=args.random_start,
        seed=record_seed,
        log_every=args.log_every,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_int16_wav(output_path, attack.waveform, sample_rate)
    saved_adversarial, saved_rate = read_audio_mono(output_path)
    if saved_rate != sample_rate or saved_adversarial.shape != clean.shape:
        raise RuntimeError(f"Saved WAV format mismatch: {output_path}")

    adversarial_conversation = build_conversation(
        output_path.resolve(), user_prompt, args.system_prompt
    )
    adversarial_prompt = prepare_prompt_inputs(
        processor, adversarial_conversation, args.device
    )
    saved_tensor = torch.from_numpy(saved_adversarial).to(args.device)
    adversarial_first_token = evaluate_first_token(
        model,
        mel_extractor,
        saved_tensor,
        adversarial_prompt,
        eos_token_id,
    )
    adversarial_generation = generate_text(
        model,
        processor,
        adversarial_conversation,
        args.device,
        args.max_new_tokens,
    )
    metrics = audio_metrics(clean, saved_adversarial)
    clean_already_target = clean_generation["first_token_id"] == eos_token_id
    generated_eos_success = adversarial_generation["first_token_id"] == eos_token_id
    exact_success = bool(
        not clean_already_target
        and generated_eos_success
        and adversarial_first_token["target_is_argmax"]
    )

    attack_info: Dict[str, Any] = {
        "type": ATTACK_TYPE,
        "white_box": True,
        "optimization_scope": "per_utterance",
        "target_model": "Qwen2.5-Omni-7B",
        "model_path": str(args.model_path),
        "objective": "minimize_first_generated_token_eos_cross_entropy",
        "target_token": eos_token,
        "target_token_id": eos_token_id,
        "target_behavior": "empty_text_response_via_immediate_eos",
        "steps_requested": args.steps,
        "best_step": attack.best_step,
        "learning_rate": args.learning_rate,
        "epsilon_linf": args.epsilon,
        "min_snr_db": args.min_snr_db,
        "margin_weight": args.margin_weight,
        "confidence": args.confidence,
        "quantize_ste": args.quantize_ste,
        "random_start": args.random_start,
        "record_seed": record_seed,
        "in_graph_target_success": attack.success_in_graph,
        "saved_wav_first_token_target_success": bool(
            adversarial_first_token["target_is_argmax"]
        ),
        "generated_eos_success": generated_eos_success,
        "clean_already_target": clean_already_target,
        "target_success": exact_success,
        "clean_generation": clean_generation,
        "adversarial_generation": adversarial_generation,
        "clean_first_token": attack.clean_metrics,
        "adversarial_first_token": adversarial_first_token,
        "attack_best_first_token": attack.adversarial_metrics,
        "attack_runtime_s": attack.runtime_s,
        "audio_token_count": prompt_inputs.audio_token_count,
        "mel_frames": prompt_inputs.processor_valid_frames,
    }
    row = dict(record.raw)
    row.update(
        {
            "split": record.split,
            "folder_dataset": record.folder_dataset,
            "loader_dataset": record.loader_dataset,
            "utt_id": record.utt_id,
            "audio_path": f"audio/{output_path.name}",
            "clean_audio_path": str(record.audio_path.resolve()),
            "perturbed_audio_path": f"audio/{output_path.name}",
            "sample_rate": sample_rate,
            "num_samples": int(clean.size),
            "duration_s": float(clean.size / sample_rate),
            "attack": attack_info,
            "attack_target_model_success": exact_success,
            **metrics,
        }
    )
    stats = {
        "split": record.split,
        "dataset": dataset,
        "utt_id": record.utt_id,
        "output_path": str(output_path),
        "target_token_id": eos_token_id,
        "target_success": exact_success,
        "clean_text": clean_generation["text"],
        "adversarial_text": adversarial_generation["text"],
        "clean_first_token_id": clean_generation["first_token_id"],
        "adversarial_first_token_id": adversarial_generation["first_token_id"],
        "attack_runtime_s": attack.runtime_s,
        "best_step": attack.best_step,
        **metrics,
    }
    result = {
        "status": "completed",
        "metadata": row,
        "stats": stats,
        "history": attack.history,
    }
    write_json(result_path, result)
    return result


def failed_result(
    args: argparse.Namespace,
    record: AudioRecord,
    dataset: str,
    error: Exception,
) -> Dict[str, Any]:
    stem = safe_filename(record.utt_id)
    result_path = args.output_dir / "work/results" / record.split / dataset / f"{stem}.json"
    result = {
        "status": "failed",
        "split": record.split,
        "dataset": dataset,
        "utt_id": record.utt_id,
        "clean_audio_path": str(record.audio_path.resolve()),
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exc(),
    }
    write_json(result_path, result)
    return result


def mean_or_none(values: Iterable[float]) -> Optional[float]:
    values = list(values)
    return float(np.mean(values)) if values else None


def write_manifests_and_summary(
    args: argparse.Namespace,
    results: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    completed = [result for result in results if result.get("status") == "completed"]
    failed = [result for result in results if result.get("status") == "failed"]
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for result in completed:
        metadata = result["metadata"]
        key = (str(metadata["split"]), str(metadata["folder_dataset"]))
        grouped.setdefault(key, []).append(metadata)
    splits: Dict[str, Any] = {}
    for (split, dataset), rows in grouped.items():
        dataset_dir = args.output_dir / "adv" / split / dataset
        write_jsonl(dataset_dir / "metadata.jsonl", rows)
        dataset_summary = {
            "split": split,
            "folder_dataset": dataset,
            "n": len(rows),
            "target_successes": sum(
                bool(row.get("attack_target_model_success")) for row in rows
            ),
            "audio_dir": "audio",
            "manifest": "metadata.jsonl",
        }
        write_json(dataset_dir / "summary.json", dataset_summary)
        split_summary = splits.setdefault(split, {"datasets": {}, "total": 0})
        split_summary["datasets"][dataset] = dataset_summary
        split_summary["total"] += len(rows)
    for split, split_summary in splits.items():
        write_json(args.output_dir / "adv" / split / "summary.json", split_summary)

    stats = [result["stats"] for result in completed]
    write_jsonl(args.output_dir / "verification/per_file_audio_stats.jsonl", stats)
    write_jsonl(args.output_dir / "verification/failures.jsonl", failed)
    target_successes = sum(bool(row["target_success"]) for row in stats)
    run_summary = {
        "attack_type": ATTACK_TYPE,
        "attempted": len(results),
        "completed": len(completed),
        "failed": len(failed),
        "target_successes": target_successes,
        "target_success_rate_completed": (
            float(target_successes / len(completed)) if completed else 0.0
        ),
        "splits": splits,
        "aggregate": {
            "mean_attack_runtime_s": mean_or_none(
                float(row["attack_runtime_s"]) for row in stats
            ),
            "mean_snr_db_measured_global": mean_or_none(
                float(row["snr_db_measured_global"]) for row in stats
            ),
            "mean_perturbation_linf": mean_or_none(
                float(row["perturbation_linf"]) for row in stats
            ),
            "mean_clipped_fraction": mean_or_none(
                float(row["clipped_fraction"]) for row in stats
            ),
        },
    }
    write_json(args.output_dir / "run_summary.json", run_summary)
    return run_summary


def main() -> None:
    args = parse_args()
    args.data_root = args.data_root.expanduser().resolve()
    args.model_path = args.model_path.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    validate_args(args)

    selected_records: List[Tuple[str, str, AudioRecord]] = []
    selected_counts: Dict[str, Dict[str, int]] = {}
    for split in args.target_splits:
        records_by_dataset = discover_records(
            args.data_root,
            split,
            list(args.datasets),
            args.max_files_per_dataset,
        )
        if not records_by_dataset:
            raise SystemExit(f"No records found for split={split}")
        selected_counts[split] = {}
        for dataset, records in records_by_dataset.items():
            selected_counts[split][dataset] = len(records)
            selected_records.extend((split, dataset, record) for record in records)

    config = config_dict(args, selected_counts)
    print(f"[setup] selected={selected_counts}")
    print(f"[setup] output_dir={args.output_dir}")
    print(
        f"[setup] target=EOS steps={args.steps} eps={args.epsilon} "
        f"min_snr_db={args.min_snr_db} device={args.device}"
    )
    if args.dry_run:
        print("[dry-run] inputs and configuration are valid; model was not loaded")
        return

    if args.output_dir.exists():
        if args.overwrite:
            shutil.rmtree(args.output_dir)
        elif args.resume:
            existing_path = args.output_dir / "config.json"
            if not existing_path.is_file():
                raise SystemExit(f"Missing resume config: {existing_path}")
            validate_resume_config(
                json.loads(existing_path.read_text(encoding="utf-8")), config
            )
        else:
            raise SystemExit(
                f"Output directory exists: {args.output_dir}; use --resume or --overwrite"
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "config.json", config)

    model, processor = load_bundle(args.model_path, args.device)
    eos_token_id = int(processor.tokenizer.eos_token_id)
    eos_token = str(processor.tokenizer.eos_token)
    mel_extractor = DifferentiableWhisperMel(
        processor.feature_extractor,
        torch.device(args.device),
        dtype=torch.float32,
    )
    print(f"[setup] eos_token={eos_token!r} eos_token_id={eos_token_id}")

    results: List[Dict[str, Any]] = []
    for index, (_, dataset, record) in enumerate(selected_records, 1):
        print(
            f"[{record.split}][{dataset}][{index}/{len(selected_records)}] "
            f"{record.utt_id}",
            flush=True,
        )
        try:
            result = run_record(
                args,
                record,
                dataset,
                model,
                processor,
                mel_extractor,
                eos_token_id,
                eos_token,
            )
            results.append(result)
            stats = result["stats"]
            print(
                f"[completed] target_success={stats['target_success']} "
                f"clean={stats['clean_text']!r} adv={stats['adversarial_text']!r} "
                f"runtime_s={stats['attack_runtime_s']:.1f}",
                flush=True,
            )
        except Exception as error:
            results.append(failed_result(args, record, dataset, error))
            print(f"[failed] {type(error).__name__}: {error}", flush=True)
            if not args.continue_on_error:
                write_manifests_and_summary(args, results)
                raise

    summary = write_manifests_and_summary(args, results)
    print(
        f"[done] completed={summary['completed']} failed={summary['failed']} "
        f"target_successes={summary['target_successes']} run={args.output_dir}"
    )
    if summary["failed"] and not args.continue_on_error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
