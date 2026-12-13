from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .audio_utils import audio_stats, measured_snr_db, normalize_rms_budget, write_int16_wav
from .config import AudioRecord, MixConfig
from .data_io import read_audio_mono, write_json, write_jsonl


def tile_or_truncate_template(template: np.ndarray, target_len: int, offset: int = 0) -> np.ndarray:
    if target_len <= 0:
        return np.empty(0, dtype=np.float32)
    if template.size == 0:
        return np.zeros(target_len, dtype=np.float32)
    if offset:
        offset = int(offset) % template.size
        template = np.concatenate((template[offset:], template[:offset]))
    reps = int(np.ceil(target_len / template.size))
    return np.tile(template, reps)[:target_len].astype(np.float32)


def template_offset_samples(policy: str, record: AudioRecord, template_len: int) -> int:
    if policy == "start" or template_len <= 0:
        return 0
    if policy == "hash":
        h = hashlib.sha1(f"{record.folder_dataset}/{record.utt_id}".encode()).digest()
        return int.from_bytes(h[:4], "little") % template_len
    raise ValueError(f"Unknown template offset policy: {policy}")


def mix_attack(clean: np.ndarray, perturb: np.ndarray) -> Dict[str, object]:
    pre_clip = clean.astype(np.float64) + perturb.astype(np.float64)
    clipped_fraction = float(np.mean(np.abs(pre_clip) > 1.0)) if pre_clip.size else 0.0
    adv = np.clip(pre_clip, -1.0, 1.0).astype(np.float32)
    mask = np.abs(perturb) > 1e-12
    return {
        "adv": adv,
        "clipped_fraction": clipped_fraction,
        "snr_db_global": measured_snr_db(clean, adv),
        "snr_db_active": measured_snr_db(clean, adv, mask=mask) if mask.any() else float("inf"),
        "audio_stats_clean": audio_stats(clean),
        "audio_stats_perturbation": audio_stats(perturb),
        "audio_stats_adversarial": audio_stats(adv),
    }


def export_split(records_by_dataset: Dict[str, List[AudioRecord]], template: np.ndarray,
                 template_sample_rate: int, split_out_dir: Path, mix_cfg: MixConfig,
                 attack_info: Dict[str, object]) -> Dict[str, object]:
    split_summary: Dict[str, object] = {"datasets": {}, "total": 0}
    per_file_stats: List[Dict[str, object]] = []
    for dataset, records in records_by_dataset.items():
        dataset_dir = split_out_dir / dataset
        audio_dir = dataset_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        metadata_rows: List[Dict[str, object]] = []
        for record in records:
            clean, sr = read_audio_mono(record.audio_path)
            if sr != template_sample_rate:
                raise RuntimeError(f"Sample-rate mismatch for {record.audio_path}: {sr} != {template_sample_rate}")
            offset = template_offset_samples(mix_cfg.template_offset_policy, record, template.size)
            perturb = tile_or_truncate_template(template, clean.size, offset)
            budget = normalize_rms_budget(
                perturb, float(attack_info.get("rms_budget", 4.0))
            )
            perturb, budget_stats = budget
            mixed = mix_attack(clean, perturb)
            out_name = f"{record.utt_id}.wav"
            out_path = audio_dir / out_name
            write_int16_wav(out_path, mixed["adv"], sr)
            row = dict(record.raw)
            row.update({
                "split": record.split,
                "folder_dataset": record.folder_dataset,
                "loader_dataset": record.loader_dataset,
                "utt_id": record.utt_id,
                "audio_path": f"audio/{out_name}",
                "clean_audio_path": str(record.audio_path),
                "perturbed_audio_path": f"audio/{out_name}",
                "sample_rate": sr,
                "num_samples": int(clean.size),
                "duration_s": float(clean.size / sr) if sr else 0.0,
                "attack": attack_info,
                "attack_template_offset_samples": int(offset),
                "attack_template_offset_s": float(offset / sr),
                "attack_rms_budget": float(attack_info.get("rms_budget", 4.0)),
                "attack_rms_normalization": budget_stats,
                "snr_db_measured_global": mixed["snr_db_global"],
                "snr_db_measured_active": mixed["snr_db_active"],
                "clipped_fraction": mixed["clipped_fraction"],
                "perturbation_rms_pre_clip": float(budget_stats["rms_after"]),
                "audio_stats_clean": mixed["audio_stats_clean"],
                "audio_stats_perturbation": mixed["audio_stats_perturbation"],
                "audio_stats_adversarial": mixed["audio_stats_adversarial"],
            })
            metadata_rows.append(row)
            stat_row = {
                "split": record.split,
                "dataset": dataset,
                "utt_id": record.utt_id,
                "output_path": str(out_path),
                "num_samples": int(clean.size),
                "sample_rate": sr,
                "snr_db_measured_global": mixed["snr_db_global"],
                "snr_db_measured_active": mixed["snr_db_active"],
                "clipped_fraction": mixed["clipped_fraction"],
            }
            per_file_stats.append(stat_row)
        write_jsonl(dataset_dir / "metadata.jsonl", metadata_rows)
        summary = {
            "split": records[0].split if records else "",
            "folder_dataset": dataset,
            "n": len(metadata_rows),
            "audio_dir": "audio",
            "manifest": "metadata.jsonl",
        }
        write_json(dataset_dir / "summary.json", summary)
        split_summary["datasets"][dataset] = summary
        split_summary["total"] = int(split_summary["total"]) + len(metadata_rows)
    write_json(split_out_dir / "summary.json", split_summary)
    return {"summary": split_summary, "per_file_stats": per_file_stats}
