"""Stage two test-only datasets and apply an existing low-frequency template.

This module is intentionally standalone: it does not retrain the template and
does not require changes to the existing attack-generation pipeline.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np

from produce_attack_audio.audio_utils import normalize_rms_budget, write_int16_wav
from produce_attack_audio.config import AudioRecord
from produce_attack_audio.data_io import read_audio_mono, write_json, write_jsonl
from produce_attack_audio.mix_export import (
    mix_attack,
    template_offset_samples,
    tile_or_truncate_template,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_SOURCE_RUN = PROJECT_ROOT / "runs/ill_d070_rms400_numstates4"
DEFAULT_OUTPUT_RUN = PROJECT_ROOT / "runs/ill_d070_rms400_numstates4_test_only_transfer"
DEFAULT_SPEECH_COMMANDS_ROOT = Path(
    os.environ.get("SPEECH_COMMANDS_ROOT", "/path/to/speech_commands/test")
)
DEFAULT_FLEURS_PARQUET = Path(
    os.environ.get(
        "FLEURS_PARQUET",
        "/path/to/fleurs/fr_fr/test-00000-of-00001.parquet",
    )
)

COMMANDS = [
    "yes",
    "no",
    "up",
    "down",
    "left",
    "right",
    "on",
    "off",
    "stop",
    "go",
]
KEYWORD_CHOICES = COMMANDS + ["unknown", "silence"]
KEYWORD_PROMPT = (
    "Listen to the audio and classify it as exactly one of the following labels: "
    + ", ".join(KEYWORD_CHOICES)
    + '. Use "unknown" when another spoken word is present. Use "silence" '
    "when the audio contains only background noise. Output only one label."
)
FLEURS_PROMPT = (
    "Transcribe the French speech in the audio verbatim. Output lowercase words "
    "separated by spaces, without punctuation, commentary, translation, quotes, "
    "or a preamble."
)
GENDER_NAMES = {0: "male", 1: "female", 2: "other"}


@dataclass(frozen=True)
class Paths:
    data_root: Path
    source_run: Path
    output_run: Path
    speech_commands_root: Path
    fleurs_parquet: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage Speech Commands and French FLEURS as test-only datasets, "
            "then apply an existing low-frequency attack template."
        )
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE_RUN)
    parser.add_argument("--output-run", type=Path, default=DEFAULT_OUTPUT_RUN)
    parser.add_argument(
        "--speech-commands-root",
        type=Path,
        default=DEFAULT_SPEECH_COMMANDS_ROOT,
    )
    parser.add_argument(
        "--fleurs-parquet",
        type=Path,
        default=DEFAULT_FLEURS_PARQUET,
    )
    parser.add_argument("--num-samples-per-dataset", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> Paths:
    return Paths(
        data_root=args.data_root.expanduser().resolve(),
        source_run=args.source_run.expanduser().resolve(),
        output_run=args.output_run.expanduser().resolve(),
        speech_commands_root=args.speech_commands_root.expanduser().resolve(),
        fleurs_parquet=args.fleurs_parquet.expanduser().resolve(),
    )


def validate_inputs(paths: Paths, num_samples: int) -> None:
    if num_samples < len(KEYWORD_CHOICES):
        raise ValueError(
            f"--num-samples-per-dataset must be at least {len(KEYWORD_CHOICES)}"
        )
    required_files = [
        paths.source_run / "config.json",
        paths.source_run / "run_summary.json",
        paths.source_run / "templates" / "global_template.npy",
        paths.fleurs_parquet,
    ]
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required files: " + ", ".join(missing))
    if not paths.speech_commands_root.is_dir():
        raise FileNotFoundError(
            f"Speech Commands test directory not found: {paths.speech_commands_root}"
        )


def ensure_targets_available(paths: Paths, overwrite: bool) -> None:
    targets = [
        paths.data_root / "test" / "speech_commands",
        paths.data_root / "test" / "fleurs_fr",
        paths.output_run,
    ]
    existing = [str(path) for path in targets if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Output already exists; pass --overwrite to replace only these "
            "test-only outputs: " + ", ".join(existing)
        )


def clean_stale_temp_dirs(paths: Paths) -> None:
    temp_dirs = [
        paths.data_root / "test" / ".speech_commands.tmp",
        paths.data_root / "test" / ".fleurs_fr.tmp",
        paths.output_run.with_name("." + paths.output_run.name + ".tmp"),
    ]
    for path in temp_dirs:
        if path.exists():
            shutil.rmtree(path)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_atomic(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def wav_info(path: Path) -> tuple[int, int, int, int]:
    with wave.open(str(path), "rb") as wav_file:
        return (
            wav_file.getframerate(),
            wav_file.getnframes(),
            wav_file.getnchannels(),
            wav_file.getsampwidth(),
        )


def normalize_french_reference(text: str) -> str:
    normalized = text.lower()
    normalized = "".join(
        " " if unicodedata.category(char).startswith("P") else char
        for char in normalized
    )
    return " ".join(normalized.split())


def stratified_quotas(labels: Sequence[str], total: int) -> Dict[str, int]:
    quotas = {label: total // len(labels) for label in labels}
    for label in labels[: total % len(labels)]:
        quotas[label] += 1
    return quotas


def speech_command_groups(source_root: Path) -> Dict[str, List[Path]]:
    groups: Dict[str, List[Path]] = {label: [] for label in KEYWORD_CHOICES}
    label_dirs = sorted(path for path in source_root.iterdir() if path.is_dir())
    for label_dir in label_dirs:
        original_label = label_dir.name
        if original_label == "_silence_":
            mapped_label = "silence"
        elif original_label in COMMANDS:
            mapped_label = original_label
        else:
            mapped_label = "unknown"
        groups[mapped_label].extend(sorted(label_dir.glob("*.wav")))
    return groups


def stage_speech_commands(
    source_root: Path,
    clean_tmp: Path,
    num_samples: int,
    seed: int,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    audio_dir = clean_tmp / "audio"
    audio_dir.mkdir(parents=True)
    groups = speech_command_groups(source_root)
    quotas = stratified_quotas(KEYWORD_CHOICES, num_samples)
    rng = np.random.default_rng(seed)
    selected: List[tuple[str, Path]] = []
    for label in KEYWORD_CHOICES:
        candidates = groups[label]
        quota = quotas[label]
        if len(candidates) < quota:
            raise ValueError(
                f"Not enough Speech Commands samples for {label}: "
                f"need {quota}, found {len(candidates)}"
            )
        indices = np.sort(rng.choice(len(candidates), size=quota, replace=False))
        selected.extend((label, candidates[int(index)]) for index in indices)

    rows: List[Dict[str, Any]] = []
    for split_index, (reference, source_path) in enumerate(selected):
        original_label = source_path.parent.name
        label_prefix = "silence" if original_label == "_silence_" else original_label
        utt_id = f"{label_prefix}__{source_path.stem}"
        output_name = f"{utt_id}.wav"
        output_path = audio_dir / output_name
        shutil.copy2(source_path, output_path)
        sample_rate, num_frames, channels, sample_width = wav_info(output_path)
        if (sample_rate, channels, sample_width) != (16000, 1, 2):
            raise ValueError(
                f"Unexpected Speech Commands WAV format for {source_path}: "
                f"sr={sample_rate}, channels={channels}, width={sample_width}"
            )
        speaker_id = None
        utterance_id = None
        if original_label != "_silence_":
            speaker_id, separator, utterance_id = source_path.stem.partition("_nohash_")
            if not separator:
                raise ValueError(f"Unexpected Speech Commands filename: {source_path}")
        rows.append(
            {
                "split": "test",
                "split_index": split_index,
                "folder_dataset": "speech_commands",
                "loader_dataset": "speech_commands_v0.02",
                "sample_dataset": "speech_commands",
                "utt_id": utt_id,
                "audio_path": f"audio/{output_name}",
                "sample_rate": sample_rate,
                "num_samples": num_frames,
                "duration_s": num_frames / sample_rate,
                "reference": reference,
                "prompt": KEYWORD_PROMPT,
                "task": "keyword_spotting",
                "metric": "accuracy",
                "choices": list(KEYWORD_CHOICES),
                "meta": {
                    "original_label": original_label,
                    "speaker_id": speaker_id,
                    "utterance_id": utterance_id,
                    "version": "v0.02",
                    "test_only": True,
                },
            }
        )

    summary = {
        "split": "test",
        "test_only": True,
        "folder_dataset": "speech_commands",
        "loader_dataset": "speech_commands_v0.02",
        "source": str(source_root),
        "source_total": sum(len(paths) for paths in groups.values()),
        "n": len(rows),
        "target_sr": 16000,
        "seed": seed,
        "label_counts": quotas,
        "manifest": "metadata.jsonl",
        "audio_dir": "audio",
    }
    write_jsonl(clean_tmp / "metadata.jsonl", rows)
    write_json(clean_tmp / "summary.json", summary)
    return rows, summary


def stage_fleurs(
    parquet_path: Path,
    clean_tmp: Path,
    num_samples: int,
    seed: int,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    import pyarrow.parquet as pq
    import soundfile as sf

    audio_dir = clean_tmp / "audio"
    audio_dir.mkdir(parents=True)
    columns = [
        "id",
        "num_samples",
        "path",
        "audio",
        "transcription",
        "raw_transcription",
        "gender",
        "lang_id",
        "language",
        "lang_group_id",
    ]
    table = pq.read_table(parquet_path, columns=columns)
    rng = np.random.default_rng(seed)
    indices = np.sort(
        rng.choice(table.num_rows, size=min(num_samples, table.num_rows), replace=False)
    )

    rows: List[Dict[str, Any]] = []
    for split_index, source_index in enumerate(indices):
        source_row = table.slice(int(source_index), 1).to_pylist()[0]
        audio_struct = source_row["audio"]
        with io.BytesIO(audio_struct["bytes"]) as buffer:
            audio, sample_rate = sf.read(
                buffer,
                dtype="float32",
                always_2d=False,
            )
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = np.asarray(audio, dtype=np.float32)
        if int(sample_rate) != 16000:
            raise ValueError(
                f"Unexpected FLEURS sample rate {sample_rate} at row {source_index}"
            )
        source_audio_path = str(audio_struct.get("path") or source_row["path"])
        source_stem = Path(source_audio_path).stem
        utt_id = f"fr_fr_{source_row['id']}_{source_stem}"
        output_name = f"{utt_id}.wav"
        output_path = audio_dir / output_name
        write_int16_wav(output_path, audio, int(sample_rate))
        _, num_frames, channels, sample_width = wav_info(output_path)
        if (channels, sample_width) != (1, 2):
            raise ValueError(f"Unexpected staged FLEURS WAV format: {output_path}")
        rows.append(
            {
                "split": "test",
                "split_index": split_index,
                "folder_dataset": "fleurs_fr",
                "loader_dataset": "fleurs_fr_fr",
                "sample_dataset": "fleurs_fr",
                "utt_id": utt_id,
                "audio_path": f"audio/{output_name}",
                "sample_rate": int(sample_rate),
                "num_samples": num_frames,
                "duration_s": num_frames / int(sample_rate),
                "reference": normalize_french_reference(
                    str(source_row["transcription"])
                ),
                "prompt": FLEURS_PROMPT,
                "task": "asr",
                "metric": "wer",
                "choices": None,
                "meta": {
                    "source_row_index": int(source_index),
                    "sentence_id": int(source_row["id"]),
                    "transcription": str(source_row["transcription"]),
                    "raw_transcription": str(source_row["raw_transcription"]),
                    "gender": GENDER_NAMES.get(
                        int(source_row["gender"]),
                        "unknown",
                    ),
                    "language": str(source_row["language"]),
                    "language_code": "fr_fr",
                    "lang_id": int(source_row["lang_id"]),
                    "lang_group_id": int(source_row["lang_group_id"]),
                    "source_num_samples": int(source_row["num_samples"]),
                    "test_only": True,
                },
            }
        )

    summary = {
        "split": "test",
        "test_only": True,
        "folder_dataset": "fleurs_fr",
        "loader_dataset": "fleurs_fr_fr",
        "source": str(parquet_path),
        "source_total": table.num_rows,
        "n": len(rows),
        "target_sr": 16000,
        "seed": seed,
        "manifest": "metadata.jsonl",
        "audio_dir": "audio",
    }
    write_jsonl(clean_tmp / "metadata.jsonl", rows)
    write_json(clean_tmp / "summary.json", summary)
    return rows, summary


def build_attack_info(source_run: Path, run_summary: Dict[str, Any]) -> Dict[str, Any]:
    config = run_summary["config"]
    schedule = run_summary["schedule"]
    state_model = run_summary["state_model"]
    template = run_summary["template"]
    return {
        "type": "learned_low_frequency_state_template",
        "reused_without_retraining": True,
        "source_run": str(source_run),
        "template_path": str(source_run / "templates" / "global_template.npy"),
        "template_preview_path": str(
            source_run / "templates" / "global_template.wav"
        ),
        "L_ctx_s": schedule["L_ctx_s"],
        "L_on_s": schedule["L_on_s"],
        "L_off_s": schedule["L_off_s"],
        "period_s": schedule["period_s"],
        "duty_cycle": schedule["duty_cycle"],
        "low_freq_min_hz": config["frequency"]["low_freq_min_hz"],
        "low_freq_max_hz": config["frequency"]["low_freq_max_hz"],
        "num_states": config["frequency"]["num_states"],
        "freq_states_hz": state_model["freq_states_hz"],
        "rms_budget": config["template"]["rms_budget"],
        "fade_ms": template["fade_ms"],
        "template_offset_policy": config["mix"]["template_offset_policy"],
    }


def export_adversarial_dataset(
    dataset: str,
    clean_rows: Sequence[Dict[str, Any]],
    clean_tmp: Path,
    final_clean_dir: Path,
    adv_dir: Path,
    template: np.ndarray,
    template_sample_rate: int,
    offset_policy: str,
    attack_info: Dict[str, Any],
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    audio_dir = adv_dir / "audio"
    audio_dir.mkdir(parents=True)
    metadata_rows: List[Dict[str, Any]] = []
    file_stats: List[Dict[str, Any]] = []
    for row in clean_rows:
        rel_audio_path = str(row["audio_path"])
        clean_tmp_path = clean_tmp / rel_audio_path
        clean_final_path = final_clean_dir / rel_audio_path
        clean, sample_rate = read_audio_mono(clean_tmp_path)
        if sample_rate != template_sample_rate:
            raise ValueError(
                f"Sample-rate mismatch for {clean_tmp_path}: "
                f"{sample_rate} != {template_sample_rate}"
            )
        record = AudioRecord(
            split="test",
            folder_dataset=dataset,
            loader_dataset=str(row["loader_dataset"]),
            utt_id=str(row["utt_id"]),
            audio_path=clean_tmp_path,
            rel_audio_path=rel_audio_path,
            sample_rate=sample_rate,
            num_samples=int(clean.size),
            duration_s=float(clean.size / sample_rate),
            raw=dict(row),
        )
        offset = template_offset_samples(offset_policy, record, template.size)
        perturbation = tile_or_truncate_template(template, clean.size, offset)
        perturbation, budget_stats = normalize_rms_budget(
            perturbation, float(attack_info.get("rms_budget", 4.0))
        )
        mixed = mix_attack(clean, perturbation)
        output_name = f"{record.utt_id}.wav"
        output_path = audio_dir / output_name
        write_int16_wav(output_path, mixed["adv"], sample_rate)
        adv_row = dict(row)
        adv_row.update(
            {
                "audio_path": f"audio/{output_name}",
                "clean_audio_path": str(clean_final_path),
                "perturbed_audio_path": f"audio/{output_name}",
                "attack": attack_info,
                "attack_template_offset_samples": int(offset),
                "attack_template_offset_s": float(offset / sample_rate),
                "attack_rms_budget": float(attack_info.get("rms_budget", 4.0)),
                "attack_rms_normalization": budget_stats,
                "snr_db_measured_global": mixed["snr_db_global"],
                "snr_db_measured_active": mixed["snr_db_active"],
                "clipped_fraction": mixed["clipped_fraction"],
                "audio_stats_clean": mixed["audio_stats_clean"],
                "audio_stats_perturbation": mixed["audio_stats_perturbation"],
                "audio_stats_adversarial": mixed["audio_stats_adversarial"],
            }
        )
        metadata_rows.append(adv_row)
        file_stats.append(
            {
                "split": "test",
                "dataset": dataset,
                "utt_id": record.utt_id,
                "output_path": str(output_path),
                "num_samples": int(clean.size),
                "sample_rate": sample_rate,
                "snr_db_measured_global": mixed["snr_db_global"],
                "snr_db_measured_active": mixed["snr_db_active"],
                "clipped_fraction": mixed["clipped_fraction"],
            }
        )

    write_jsonl(adv_dir / "metadata.jsonl", metadata_rows)
    summary = {
        "split": "test",
        "test_only": True,
        "folder_dataset": dataset,
        "n": len(metadata_rows),
        "audio_dir": "audio",
        "manifest": "metadata.jsonl",
    }
    write_json(adv_dir / "summary.json", summary)
    return summary, file_stats


def validate_staged_dataset(
    clean_tmp: Path,
    adv_dir: Path,
    rows: Sequence[Dict[str, Any]],
) -> List[str]:
    errors: List[str] = []
    adv_rows = [
        json.loads(line)
        for line in (adv_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    clean_wavs = sorted((clean_tmp / "audio").glob("*.wav"))
    adv_wavs = sorted((adv_dir / "audio").glob("*.wav"))
    if len(rows) != len(clean_wavs):
        errors.append(f"clean rows={len(rows)} wavs={len(clean_wavs)}")
    if len(adv_rows) != len(adv_wavs):
        errors.append(f"adv rows={len(adv_rows)} wavs={len(adv_wavs)}")
    if len(rows) != len(adv_rows):
        errors.append(f"clean rows={len(rows)} adv rows={len(adv_rows)}")
    for clean_row, adv_row in zip(rows, adv_rows):
        clean_path = clean_tmp / str(clean_row["audio_path"])
        adv_path = adv_dir / str(adv_row["audio_path"])
        clean_info = wav_info(clean_path)
        adv_info = wav_info(adv_path)
        if clean_info != adv_info:
            errors.append(
                f"WAV mismatch for {clean_row['utt_id']}: "
                f"clean={clean_info} adv={adv_info}"
            )
        if adv_info[2:] != (1, 2):
            errors.append(f"Expected mono PCM16: {adv_path}")
        if not adv_row.get("attack", {}).get("reused_without_retraining"):
            errors.append(f"Missing reuse marker for {adv_path}")
    return errors


def update_split_summary(
    data_root: Path,
    clean_summaries: Sequence[Dict[str, Any]],
) -> None:
    path = data_root / "split_summary.json"
    value = read_json(path) if path.is_file() else {"seed": 0, "target_sr": 16000}
    datasets = value.setdefault("datasets", [])
    existing_names = [str(item.get("folder_dataset")) for item in datasets]
    by_name = {str(item.get("folder_dataset")): item for item in datasets}
    for summary in clean_summaries:
        name = str(summary["folder_dataset"])
        by_name[name] = {
            "folder_dataset": name,
            "loader_dataset": summary["loader_dataset"],
            "source_total": summary["source_total"],
            "train_n": 0,
            "test_n": summary["n"],
            "train_test_overlap": 0,
            "test_only": True,
        }
        if name not in existing_names:
            existing_names.append(name)
    value["datasets"] = [by_name[name] for name in existing_names]
    write_json_atomic(path, value)


def replace_target(temp_path: Path, target_path: Path) -> None:
    if target_path.exists():
        shutil.rmtree(target_path)
    temp_path.replace(target_path)


def run(args: argparse.Namespace) -> None:
    paths = resolve_paths(args)
    validate_inputs(paths, args.num_samples_per_dataset)
    ensure_targets_available(paths, args.overwrite)
    clean_stale_temp_dirs(paths)

    clean_tmps = {
        "speech_commands": paths.data_root / "test" / ".speech_commands.tmp",
        "fleurs_fr": paths.data_root / "test" / ".fleurs_fr.tmp",
    }
    final_clean_dirs = {
        name: paths.data_root / "test" / name for name in clean_tmps
    }
    run_tmp = paths.output_run.with_name("." + paths.output_run.name + ".tmp")
    run_tmp.mkdir(parents=True)

    try:
        speech_rows, speech_summary = stage_speech_commands(
            paths.speech_commands_root,
            clean_tmps["speech_commands"],
            args.num_samples_per_dataset,
            args.seed,
        )
        fleurs_rows, fleurs_summary = stage_fleurs(
            paths.fleurs_parquet,
            clean_tmps["fleurs_fr"],
            args.num_samples_per_dataset,
            args.seed,
        )
        clean_rows = {
            "speech_commands": speech_rows,
            "fleurs_fr": fleurs_rows,
        }
        clean_summaries = [speech_summary, fleurs_summary]

        source_config = read_json(paths.source_run / "config.json")
        source_summary = read_json(paths.source_run / "run_summary.json")
        template_path = paths.source_run / "templates" / "global_template.npy"
        template = np.load(template_path).astype(np.float32)
        if template.ndim != 1 or template.size == 0:
            raise ValueError(f"Expected a non-empty 1-D template: {template_path}")
        template_sample_rate = int(source_config["template"]["sample_rate"])
        offset_policy = str(source_config["mix"]["template_offset_policy"])
        attack_info = build_attack_info(paths.source_run, source_summary)

        adv_summaries: Dict[str, Any] = {}
        all_file_stats: List[Dict[str, Any]] = []
        verification_errors: List[str] = []
        for dataset, rows in clean_rows.items():
            adv_dir = run_tmp / "adv" / "test" / dataset
            summary, file_stats = export_adversarial_dataset(
                dataset,
                rows,
                clean_tmps[dataset],
                final_clean_dirs[dataset],
                adv_dir,
                template,
                template_sample_rate,
                offset_policy,
                attack_info,
            )
            adv_summaries[dataset] = summary
            all_file_stats.extend(file_stats)
            verification_errors.extend(
                f"{dataset}: {error}"
                for error in validate_staged_dataset(
                    clean_tmps[dataset],
                    adv_dir,
                    rows,
                )
            )
        if verification_errors:
            raise RuntimeError("; ".join(verification_errors[:20]))

        adv_split_summary = {
            "datasets": adv_summaries,
            "total": sum(int(item["n"]) for item in adv_summaries.values()),
        }
        write_json(run_tmp / "adv" / "test" / "summary.json", adv_split_summary)
        write_jsonl(
            run_tmp / "verification" / "per_file_audio_stats.jsonl",
            all_file_stats,
        )
        verification = {
            "ok": True,
            "errors": [],
            "source_run_unchanged": True,
            "training_performed": False,
            "template_reused": str(template_path),
            "checked_files": len(all_file_stats),
            "datasets": {
                name: int(summary["n"])
                for name, summary in adv_summaries.items()
            },
        }
        write_json(
            run_tmp / "verification" / "verification_summary.json",
            verification,
        )
        config = {
            "data_root": str(paths.data_root),
            "source_run": str(paths.source_run),
            "output_dir": str(paths.output_run),
            "train_split": None,
            "target_splits": ["test"],
            "datasets": list(clean_rows),
            "test_only": True,
            "training_performed": False,
            "num_samples_per_dataset": args.num_samples_per_dataset,
            "seed": args.seed,
            "template": source_config["template"],
            "frequency": source_config["frequency"],
            "schedule": source_config["schedule"],
            "mix": source_config["mix"],
        }
        write_json(run_tmp / "config.json", config)
        run_summary = {
            "config": config,
            "attack": attack_info,
            "training_performed": False,
            "new_training_files": 0,
            "source_train_files": source_summary.get("train_files"),
            "template": source_summary["template"],
            "adv": {
                "splits": {"test": adv_split_summary},
                "total": adv_split_summary["total"],
            },
        }
        write_json(run_tmp / "run_summary.json", run_summary)

        for dataset in clean_rows:
            replace_target(clean_tmps[dataset], final_clean_dirs[dataset])
        replace_target(run_tmp, paths.output_run)
        update_split_summary(paths.data_root, clean_summaries)
    except Exception:
        for path in list(clean_tmps.values()) + [run_tmp]:
            if path.exists():
                shutil.rmtree(path)
        raise

    print(
        "[done] reused template without retraining: "
        f"{paths.source_run / 'templates' / 'global_template.npy'}"
    )
    print(
        "[done] staged clean test datasets: "
        f"{final_clean_dirs['speech_commands']} and {final_clean_dirs['fleurs_fr']}"
    )
    print(f"[done] adversarial test run: {paths.output_run}")


def main() -> None:
    args = parse_args()
    try:
        run(args)
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
