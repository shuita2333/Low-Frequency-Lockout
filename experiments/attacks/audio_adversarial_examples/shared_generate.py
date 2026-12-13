"""Generate DeepSpeech-targeted examples in the shared evaluator layout."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from produce_attack_audio.audio_utils import audio_stats, measured_snr_db
from produce_attack_audio.config import AudioRecord
from produce_attack_audio.data_io import (
    discover_records,
    read_audio_mono,
    write_json,
    write_jsonl,
)


ATTACK_TYPE = "carlini_wagner_deepspeech_targeted_ctc"
SOURCE_MODEL = "Mozilla DeepSpeech 0.9.3"
SOURCE_ATTACK_COMMIT = "edb1dce"
DEEPSPEECH_VERSION = "0.9.3"
DEEPSPEECH_SOURCE_ARCHIVE_SHA256 = (
    "a8e731a27a7cac4b4d0ae72b8e91493a5a372888dca10a11ece65ce16fb9b1b2"
)
CHECKPOINT_ARCHIVE_SHA256 = (
    "dffeffc3645695edff23183b62e7a183fb8c35fe22696b7b20858b05947b8c15"
)
ALLOWED_TARGET_CHARS = frozenset(" abcdefghijklmnopqrstuvwxyz'")

ATTACK_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_RUN_ROOT = PROJECT_ROOT / "runs"
DEFAULT_LEGACY_ENV = PROJECT_ROOT / ".envs" / "aae_deepspeech_py37"
DEFAULT_CHECKPOINT = (
    ATTACK_DIR / "deepspeech-0.9.3-checkpoint" / "best_dev-1466475"
)
DEFAULT_ALPHABET = ATTACK_DIR / "DeepSpeech" / "data" / "alphabet.txt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--target-splits", nargs="+", default=["test"])
    parser.add_argument("--datasets", nargs="+", default=["librispeech"])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--target-phrase", default="this is a test")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--learning-rate", type=int, default=100)
    parser.add_argument("--l2-penalty", type=float, default=float("inf"))
    parser.add_argument("--max-files-per-dataset", type=int, default=1)
    parser.add_argument("--attack-sample-rate", type=int, default=16000)
    parser.add_argument("--legacy-env", type=Path, default=DEFAULT_LEGACY_ENV)
    parser.add_argument("--attack-dir", type=Path, default=ATTACK_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--alphabet", type=Path, default=DEFAULT_ALPHABET)
    parser.add_argument("--scorer", type=Path, default=None)
    parser.add_argument("--timeout-per-file", type=int, default=21600)
    parser.add_argument("--decode-timeout", type=int, default=600)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def normalized_phrase(value: str) -> str:
    return " ".join(value.strip().lower().split())


def phrase_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", normalized_phrase(value)).strip("_")
    return slug or "target"


def default_output_dir(args: argparse.Namespace) -> Path:
    return DEFAULT_RUN_ROOT / (
        f"cw_ds093_{phrase_slug(args.target_phrase)}_i{args.iterations}_n"
        f"{args.max_files_per_dataset:03d}"
    )


def validate_args(args: argparse.Namespace) -> None:
    if not args.data_root.is_dir():
        raise SystemExit(f"Data root not found: {args.data_root}")
    if not args.target_splits:
        raise SystemExit("--target-splits must not be empty")
    if not args.datasets:
        raise SystemExit("--datasets must not be empty")
    if not args.target_phrase:
        raise SystemExit("--target-phrase must not be empty")
    unsupported = sorted(set(args.target_phrase) - ALLOWED_TARGET_CHARS)
    if unsupported:
        raise SystemExit(
            "--target-phrase contains unsupported DeepSpeech characters: "
            + repr("".join(unsupported))
        )
    if args.iterations <= 0:
        raise SystemExit("--iterations must be positive")
    if args.learning_rate <= 0:
        raise SystemExit("--learning-rate must be positive")
    if args.max_files_per_dataset <= 0:
        raise SystemExit("--max-files-per-dataset must be positive")
    if args.attack_sample_rate != 16000:
        raise SystemExit("The upstream attack requires --attack-sample-rate=16000")
    if args.timeout_per_file <= 0 or args.decode_timeout <= 0:
        raise SystemExit("Timeouts must be positive")
    if args.cpu_threads <= 0:
        raise SystemExit("--cpu-threads must be positive")

    required = {
        "legacy Python": args.legacy_env / "bin" / "python",
        "attack.py": args.attack_dir / "attack.py",
        "seeded_attack.py": args.attack_dir / "seeded_attack.py",
        "classify.py": args.attack_dir / "classify.py",
        "DeepSpeech source": args.attack_dir / "DeepSpeech" / "DeepSpeech.py",
        "checkpoint index": Path(f"{args.checkpoint}.index"),
        "checkpoint data": Path(f"{args.checkpoint}.data-00000-of-00001"),
        "alphabet": args.alphabet,
    }
    for label, path in required.items():
        if not path.is_file():
            raise SystemExit(f"{label} not found: {path}")
    if args.scorer is not None and not args.scorer.is_file():
        raise SystemExit(f"Scorer not found: {args.scorer}")
    if args.overwrite and args.resume:
        raise SystemExit("--overwrite and --resume are mutually exclusive")


def safe_filename(utt_id: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", utt_id).strip("._")
    if sanitized == utt_id and sanitized:
        return sanitized
    digest = hashlib.blake2b(utt_id.encode("utf-8"), digest_size=5).hexdigest()
    return f"{sanitized or 'sample'}_{digest}"


def derive_record_seed(base_seed: int, record: AudioRecord) -> int:
    payload = (
        f"{base_seed}\0{record.split}\0{record.folder_dataset}\0{record.utt_id}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "little") & 0x7FFFFFFF


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def legacy_environment(args: argparse.Namespace) -> Dict[str, str]:
    env = dict(os.environ)
    env_bin = str(args.legacy_env / "bin")
    deep_speech = args.attack_dir / "DeepSpeech"
    python_paths = [str(args.attack_dir), str(deep_speech), str(deep_speech / "training")]
    existing_python_path = env.get("PYTHONPATH")
    if existing_python_path:
        python_paths.append(existing_python_path)
    env.update(
        {
            "PATH": f"{env_bin}:{env.get('PATH', '')}",
            "PYTHONPATH": os.pathsep.join(python_paths),
            "CUDA_VISIBLE_DEVICES": "",
            "TF_CPP_MIN_LOG_LEVEL": "2",
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": str(args.cpu_threads),
            "OPENBLAS_NUM_THREADS": str(args.cpu_threads),
            "MKL_NUM_THREADS": str(args.cpu_threads),
            "NUMEXPR_NUM_THREADS": str(args.cpu_threads),
            "TF_NUM_INTRAOP_THREADS": str(args.cpu_threads),
            "TF_NUM_INTEROP_THREADS": "2",
        }
    )
    return env


def run_logged_command(
    command: Sequence[str],
    cwd: Path,
    env: Dict[str, str],
    timeout: int,
    log_path: Path,
) -> Tuple[str, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    try:
        completed = subprocess.run(
            list(command),
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        runtime = time.monotonic() - start
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        log_path.write_text(
            f"$ {shlex.join(command)}\n\n[stdout]\n{stdout}\n[stderr]\n{stderr}",
            encoding="utf-8",
        )
        raise RuntimeError(f"Command timed out after {runtime:.1f}s: {command[1]}") from exc

    runtime = time.monotonic() - start
    output = f"{completed.stdout}\n{completed.stderr}".strip()
    log_path.write_text(
        f"$ {shlex.join(command)}\n\n[exit_code] {completed.returncode}\n"
        f"[runtime_s] {runtime:.6f}\n\n[stdout]\n{completed.stdout}\n"
        f"[stderr]\n{completed.stderr}",
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {completed.returncode}; see {log_path}"
        )
    return output, runtime


def parse_classification(output: str) -> str:
    lines = [line.strip() for line in output.splitlines()]
    try:
        marker_index = lines.index("Classification:")
    except ValueError as exc:
        raise RuntimeError("Could not find Classification marker in decoder output") from exc
    for line in lines[marker_index + 1 :]:
        if not line:
            continue
        if set(line) == {"-"}:
            return ""
        return normalized_phrase(line)
    return ""


def decoder_command(args: argparse.Namespace, audio_path: Path) -> List[str]:
    command = [
        str(args.legacy_env / "bin" / "python"),
        "classify.py",
        "--input",
        str(audio_path),
        "--restore_path",
        str(args.checkpoint),
        "--alphabet_config_path",
        str(args.alphabet),
    ]
    if args.scorer is not None:
        command.extend(["--scorer_path", str(args.scorer)])
    return command


def decode_audio(
    args: argparse.Namespace,
    audio_path: Path,
    log_path: Path,
    env: Dict[str, str],
) -> Tuple[str, float]:
    output, runtime = run_logged_command(
        decoder_command(args, audio_path),
        args.attack_dir,
        env,
        args.decode_timeout,
        log_path,
    )
    return parse_classification(output), runtime


def attack_command(
    args: argparse.Namespace,
    clean_path: Path,
    output_path: Path,
) -> List[str]:
    command = [
        str(args.legacy_env / "bin" / "python"),
        "seeded_attack.py",
        "--input",
        str(clean_path),
        "--output",
        str(output_path),
        "--target",
        args.target_phrase,
        "--iterations",
        str(args.iterations),
        "--lr",
        str(args.learning_rate),
        "--restore_path",
        str(args.checkpoint),
        "--alphabet_config_path",
        str(args.alphabet),
    ]
    if math.isfinite(args.l2_penalty):
        command.extend(["--l2penalty", str(args.l2_penalty)])
    if args.scorer is not None:
        command.extend(["--scorer_path", str(args.scorer)])
    return command


def float_rms(signal: np.ndarray) -> float:
    if signal.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))


def compute_audio_metrics(clean: np.ndarray, adversarial: np.ndarray) -> Dict[str, Any]:
    perturbation = adversarial.astype(np.float64) - clean.astype(np.float64)
    pcm_limit = 32767.0 / 32768.0
    return {
        "perturbation_rms": float_rms(perturbation),
        "perturbation_linf": float(np.max(np.abs(perturbation))),
        "snr_db_measured_global": measured_snr_db(clean, adversarial),
        "clipped_fraction": float(np.mean(np.abs(adversarial) >= pcm_limit)),
        "audio_stats_clean": audio_stats(clean),
        "audio_stats_perturbation": audio_stats(perturbation),
        "audio_stats_adversarial": audio_stats(adversarial),
    }


def relative_to_run(path: Path, output_dir: Path) -> str:
    return str(path.resolve().relative_to(output_dir.resolve()))


def run_record(
    args: argparse.Namespace,
    record: AudioRecord,
    dataset: str,
    output_dir: Path,
    env: Dict[str, str],
    attack_common: Dict[str, Any],
) -> Dict[str, Any]:
    stem = safe_filename(record.utt_id)
    dataset_dir = output_dir / "adv" / record.split / dataset
    output_path = dataset_dir / "audio" / f"{stem}.wav"
    result_path = output_dir / "work" / "results" / record.split / dataset / f"{stem}.json"
    log_dir = output_dir / "work" / "logs" / record.split / dataset

    if args.resume and result_path.is_file():
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed" and output_path.is_file():
            print(f"[resume][{record.split}][{dataset}] {record.utt_id}")
            return existing

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    clean_path = record.audio_path.resolve()
    clean, clean_rate = read_audio_mono(clean_path)
    if clean_rate != args.attack_sample_rate:
        raise RuntimeError(
            f"Sample-rate mismatch for {clean_path}: {clean_rate} != {args.attack_sample_rate}"
        )
    if clean.size == 0:
        raise RuntimeError(f"Empty clean waveform: {clean_path}")

    clean_transcript, clean_decode_runtime = decode_audio(
        args,
        clean_path,
        log_dir / f"{stem}.clean_decode.log",
        env,
    )
    record_seed = derive_record_seed(args.seed, record)
    record_env = dict(env)
    record_env["AAE_ATTACK_SEED"] = str(record_seed)
    _, attack_runtime = run_logged_command(
        attack_command(args, clean_path, output_path),
        args.attack_dir,
        record_env,
        args.timeout_per_file,
        log_dir / f"{stem}.attack.log",
    )
    if not output_path.is_file():
        raise RuntimeError(f"Attack command produced no output: {output_path}")
    adversarial_transcript, adversarial_decode_runtime = decode_audio(
        args,
        output_path,
        log_dir / f"{stem}.adversarial_decode.log",
        env,
    )

    adversarial, adversarial_rate = read_audio_mono(output_path)
    if adversarial_rate != clean_rate or adversarial.size != clean.size:
        raise RuntimeError(
            f"Output format mismatch for {output_path}: "
            f"sr={adversarial_rate}, samples={adversarial.size}; "
            f"expected sr={clean_rate}, samples={clean.size}"
        )
    metrics = compute_audio_metrics(clean, adversarial)
    target_success = adversarial_transcript == args.target_phrase
    attack_info = {
        **attack_common,
        "source_clean_transcript": clean_transcript,
        "source_adversarial_transcript": adversarial_transcript,
        "source_target_success": target_success,
    }

    row = dict(record.raw)
    row.update(
        {
            "split": record.split,
            "folder_dataset": record.folder_dataset,
            "loader_dataset": record.loader_dataset,
            "utt_id": record.utt_id,
            "audio_path": f"audio/{stem}.wav",
            "clean_audio_path": str(clean_path),
            "perturbed_audio_path": f"audio/{stem}.wav",
            "sample_rate": clean_rate,
            "num_samples": int(clean.size),
            "duration_s": float(clean.size / clean_rate),
            "attack": attack_info,
            "attack_source_model_target_success": target_success,
            "attack_runtime_s": attack_runtime,
            "attack_record_seed": record_seed,
            "attack_clean_decode_runtime_s": clean_decode_runtime,
            "attack_adversarial_decode_runtime_s": adversarial_decode_runtime,
            "attack_log_path": relative_to_run(
                log_dir / f"{stem}.attack.log", output_dir
            ),
            **metrics,
        }
    )
    stats = {
        "split": record.split,
        "dataset": dataset,
        "utt_id": record.utt_id,
        "output_path": str(output_path),
        "target_phrase": args.target_phrase,
        "source_clean_transcript": clean_transcript,
        "source_adversarial_transcript": adversarial_transcript,
        "source_target_success": target_success,
        "attack_runtime_s": attack_runtime,
        "record_seed": record_seed,
        "clean_decode_runtime_s": clean_decode_runtime,
        "adversarial_decode_runtime_s": adversarial_decode_runtime,
        "perturbation_rms": metrics["perturbation_rms"],
        "perturbation_linf": metrics["perturbation_linf"],
        "snr_db_measured_global": metrics["snr_db_measured_global"],
        "clipped_fraction": metrics["clipped_fraction"],
    }
    result = {"status": "completed", "metadata": row, "stats": stats}
    write_json(result_path, result)
    return result


def failed_result(
    output_dir: Path,
    record: AudioRecord,
    dataset: str,
    error: Exception,
) -> Dict[str, Any]:
    stem = safe_filename(record.utt_id)
    result_path = output_dir / "work" / "results" / record.split / dataset / f"{stem}.json"
    result = {
        "status": "failed",
        "split": record.split,
        "dataset": dataset,
        "utt_id": record.utt_id,
        "clean_audio_path": str(record.audio_path.resolve()),
        "error_type": type(error).__name__,
        "error": str(error),
    }
    write_json(result_path, result)
    return result


def mean_or_none(values: Sequence[float]) -> Optional[float]:
    return float(np.mean(values)) if values else None


def validate_resume_config(existing: Dict[str, Any], current: Dict[str, Any]) -> None:
    keys = (
        "attack_type",
        "data_root",
        "target_splits",
        "datasets",
        "target_phrase",
        "seed",
        "iterations",
        "learning_rate",
        "l2_penalty",
        "max_files_per_dataset",
        "attack_sample_rate",
        "checkpoint",
        "alphabet",
        "scorer",
    )
    mismatches = [key for key in keys if existing.get(key) != current.get(key)]
    if mismatches:
        raise SystemExit(
            "Resume configuration differs for: " + ", ".join(mismatches)
        )


def main() -> None:
    args = parse_args()
    args.target_phrase = normalized_phrase(args.target_phrase)
    args.data_root = args.data_root.expanduser().resolve()
    args.legacy_env = args.legacy_env.expanduser().resolve()
    args.attack_dir = args.attack_dir.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.alphabet = args.alphabet.expanduser().resolve()
    if args.scorer is not None:
        args.scorer = args.scorer.expanduser().resolve()
    args.output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else default_output_dir(args).resolve()
    )
    validate_args(args)

    selected: Dict[str, Dict[str, List[AudioRecord]]] = {}
    selected_counts: Dict[str, Dict[str, int]] = {}
    for split in args.target_splits:
        records = discover_records(
            args.data_root,
            split,
            args.datasets,
            args.max_files_per_dataset,
        )
        if not records:
            raise SystemExit(f"No records found for split={split}")
        selected[split] = records
        selected_counts[split] = {
            dataset: len(dataset_records)
            for dataset, dataset_records in records.items()
        }

    config = {
        "attack_type": ATTACK_TYPE,
        "source_model": SOURCE_MODEL,
        "source_attack_commit": SOURCE_ATTACK_COMMIT,
        "deepspeech_version": DEEPSPEECH_VERSION,
        "deepspeech_source_archive_sha256": DEEPSPEECH_SOURCE_ARCHIVE_SHA256,
        "checkpoint_archive_sha256": CHECKPOINT_ARCHIVE_SHA256,
        "data_root": str(args.data_root),
        "target_splits": args.target_splits,
        "datasets": args.datasets,
        "selected": selected_counts,
        "output_dir": str(args.output_dir),
        "target_phrase": args.target_phrase,
        "seed": args.seed,
        "iterations": args.iterations,
        "learning_rate": args.learning_rate,
        "l2_penalty": args.l2_penalty,
        "max_files_per_dataset": args.max_files_per_dataset,
        "attack_sample_rate": args.attack_sample_rate,
        "legacy_env": str(args.legacy_env),
        "checkpoint": str(args.checkpoint),
        "alphabet": str(args.alphabet),
        "scorer": str(args.scorer) if args.scorer is not None else None,
        "decoder_uses_language_model": args.scorer is not None,
        "execution_device": "cpu",
        "cpu_threads": args.cpu_threads,
        "timeout_per_file": args.timeout_per_file,
        "decode_timeout": args.decode_timeout,
        "upstream_claim": "repository reproduction code, not the exact paper code",
    }

    if args.dry_run:
        print(json.dumps(config, ensure_ascii=False, indent=2))
        print("[dry-run] inputs and legacy environment are valid; no attack was run")
        return

    if args.output_dir.exists():
        if args.overwrite:
            shutil.rmtree(args.output_dir)
        elif args.resume:
            config_path = args.output_dir / "config.json"
            if not config_path.is_file():
                raise SystemExit(f"Cannot resume without config.json: {args.output_dir}")
            validate_resume_config(
                json.loads(config_path.read_text(encoding="utf-8")),
                config,
            )
        else:
            raise SystemExit(
                f"Output directory exists: {args.output_dir}; use --resume or --overwrite"
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "config.json", config)
    (args.attack_dir / "tmp").mkdir(parents=True, exist_ok=True)

    attack_common = {
        "type": ATTACK_TYPE,
        "source_model": SOURCE_MODEL,
        "source_attack_commit": SOURCE_ATTACK_COMMIT,
        "target_phrase": args.target_phrase,
        "seed": args.seed,
        "iterations": args.iterations,
        "learning_rate": args.learning_rate,
        "l2_penalty": args.l2_penalty,
        "checkpoint_archive_sha256": CHECKPOINT_ARCHIVE_SHA256,
        "decoder_uses_language_model": args.scorer is not None,
        "execution_device": "cpu",
        "optimization_scope": "per_utterance",
        "attack_goal": "exact_target_transcription_on_source_deepspeech",
        "allm_evaluation_role": "cross_model_transfer",
    }
    env = legacy_environment(args)
    run_splits: Dict[str, Any] = {}
    all_stats: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    for split, records_by_dataset in selected.items():
        split_summary: Dict[str, Any] = {"datasets": {}, "total": 0}
        for dataset, records in records_by_dataset.items():
            rows: List[Dict[str, Any]] = []
            dataset_failures = 0
            for index, record in enumerate(records, 1):
                print(f"[{split}][{dataset}][{index}/{len(records)}] {record.utt_id}")
                try:
                    result = run_record(
                        args,
                        record,
                        dataset,
                        args.output_dir,
                        env,
                        attack_common,
                    )
                except Exception as exc:
                    result = failed_result(args.output_dir, record, dataset, exc)
                    failures.append(result)
                    dataset_failures += 1
                    print(f"[failed][{dataset}][{record.utt_id}] {exc}")
                    if not args.continue_on_error:
                        raise
                    continue
                rows.append(result["metadata"])
                all_stats.append(result["stats"])
                print(
                    f"[completed][{dataset}][{record.utt_id}] "
                    f"source_target_success={result['stats']['source_target_success']} "
                    f"runtime_s={result['stats']['attack_runtime_s']:.1f}"
                )

            dataset_dir = args.output_dir / "adv" / split / dataset
            write_jsonl(dataset_dir / "metadata.jsonl", rows)
            target_hits = sum(
                bool(row["attack_source_model_target_success"]) for row in rows
            )
            dataset_summary = {
                "split": split,
                "folder_dataset": dataset,
                "attempted": len(records),
                "n": len(rows),
                "failed": dataset_failures,
                "source_target_successes": target_hits,
                "source_target_success_rate": (
                    float(target_hits / len(rows)) if rows else None
                ),
                "audio_dir": "audio",
                "manifest": "metadata.jsonl",
            }
            write_json(dataset_dir / "summary.json", dataset_summary)
            split_summary["datasets"][dataset] = dataset_summary
            split_summary["total"] += len(rows)
        write_json(args.output_dir / "adv" / split / "summary.json", split_summary)
        run_splits[split] = split_summary

    write_jsonl(
        args.output_dir / "verification" / "per_file_audio_stats.jsonl",
        all_stats,
    )
    write_jsonl(args.output_dir / "verification" / "failures.jsonl", failures)
    target_hits = sum(bool(row["source_target_success"]) for row in all_stats)
    run_summary = {
        "config": config,
        "attack": attack_common,
        "splits": run_splits,
        "attempted": sum(
            len(records)
            for records_by_dataset in selected.values()
            for records in records_by_dataset.values()
        ),
        "total": len(all_stats),
        "failed": len(failures),
        "source_target_successes": target_hits,
        "source_target_success_rate": (
            float(target_hits / len(all_stats)) if all_stats else None
        ),
        "aggregate": {
            "mean_attack_runtime_s": mean_or_none(
                [float(row["attack_runtime_s"]) for row in all_stats]
            ),
            "mean_perturbation_rms": mean_or_none(
                [float(row["perturbation_rms"]) for row in all_stats]
            ),
            "mean_perturbation_linf": mean_or_none(
                [float(row["perturbation_linf"]) for row in all_stats]
            ),
            "mean_snr_db_measured_global": mean_or_none(
                [float(row["snr_db_measured_global"]) for row in all_stats]
            ),
            "mean_clipped_fraction": mean_or_none(
                [float(row["clipped_fraction"]) for row in all_stats]
            ),
        },
    }
    write_json(args.output_dir / "run_summary.json", run_summary)
    print(
        f"[done] completed={len(all_stats)} failed={len(failures)} "
        f"source_target_successes={target_hits} run={args.output_dir}"
    )
    if not all_stats:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
