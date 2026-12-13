from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from .config import AudioRecord, DATASET_FOLDERS


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for record in records:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def read_audio_mono(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return np.asarray(audio, dtype=np.float32), int(sr)


def _record_from_manifest(split: str, dataset_dir: Path, row: Dict[str, Any]) -> AudioRecord:
    rel_audio_path = str(row.get("audio_path", ""))
    audio_path = dataset_dir / rel_audio_path
    return AudioRecord(
        split=split,
        folder_dataset=str(row.get("folder_dataset") or dataset_dir.name),
        loader_dataset=str(row.get("loader_dataset") or row.get("sample_dataset") or dataset_dir.name),
        utt_id=str(row.get("utt_id") or Path(rel_audio_path).stem),
        audio_path=audio_path,
        rel_audio_path=rel_audio_path,
        sample_rate=int(row.get("sample_rate") or 0),
        num_samples=int(row.get("num_samples") or 0),
        duration_s=float(row.get("duration_s") or 0.0),
        reference=str(row.get("reference") or ""),
        prompt=str(row.get("prompt") or ""),
        task=str(row.get("task") or ""),
        metric=str(row.get("metric") or ""),
        choices=row.get("choices"),
        meta=row.get("meta") or {},
        raw=row,
    )


def _record_from_wav(split: str, dataset_dir: Path, wav_path: Path) -> AudioRecord:
    audio, sr = read_audio_mono(wav_path)
    rel = str(wav_path.relative_to(dataset_dir))
    return AudioRecord(
        split=split,
        folder_dataset=dataset_dir.name,
        loader_dataset=dataset_dir.name,
        utt_id=wav_path.stem,
        audio_path=wav_path,
        rel_audio_path=rel,
        sample_rate=sr,
        num_samples=int(audio.size),
        duration_s=float(audio.size / sr) if sr else 0.0,
        raw={"split": split, "folder_dataset": dataset_dir.name, "utt_id": wav_path.stem,
             "audio_path": rel, "sample_rate": sr, "num_samples": int(audio.size),
             "duration_s": float(audio.size / sr) if sr else 0.0},
    )


def load_manifest_records(data_root: Path, split: str, dataset: str,
                          max_files: Optional[int] = None) -> List[AudioRecord]:
    dataset_dir = data_root / split / dataset
    manifest = dataset_dir / "metadata.jsonl"
    rows = read_jsonl(manifest)
    if rows:
        records = [_record_from_manifest(split, dataset_dir, row) for row in rows]
    else:
        records = [_record_from_wav(split, dataset_dir, wav)
                   for wav in sorted((dataset_dir / "audio").glob("*.wav"))]
    records = [r for r in records if r.audio_path.is_file()]
    if max_files is not None:
        records = records[:max_files]
    return records


def discover_datasets(data_root: Path, split: str) -> List[str]:
    split_dir = data_root / split
    if not split_dir.is_dir():
        return []
    found = []
    for dataset in DATASET_FOLDERS:
        if (split_dir / dataset / "audio").is_dir():
            found.append(dataset)
    extras = [p.name for p in sorted(split_dir.iterdir())
              if p.is_dir() and p.name not in found and (p / "audio").is_dir()]
    return found + extras


def resolve_datasets(data_root: Path, split: str, datasets: List[str]) -> List[str]:
    if len(datasets) == 1 and datasets[0] == "all":
        return discover_datasets(data_root, split)
    return datasets


def discover_records(data_root: Path, split: str, datasets: List[str],
                     max_files_per_dataset: Optional[int] = None) -> Dict[str, List[AudioRecord]]:
    resolved = resolve_datasets(data_root, split, datasets)
    out: Dict[str, List[AudioRecord]] = {}
    for dataset in resolved:
        records = load_manifest_records(data_root, split, dataset, max_files_per_dataset)
        if records:
            out[dataset] = records
    return out
