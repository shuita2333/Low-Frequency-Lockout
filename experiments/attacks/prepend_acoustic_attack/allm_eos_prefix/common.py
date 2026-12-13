from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F


SAMPLE_RATE = 16_000
PACKAGE_ROOT = Path(__file__).resolve().parent
ATTACK_ROOT = PACKAGE_ROOT.parent
PROJECT_ROOT = PACKAGE_ROOT.parents[3]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "train"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs/attacks/allm_eos_prefix"


@dataclass(frozen=True)
class AudioSample:
    dataset: str
    utt_id: str
    audio_path: Path
    prompt: str


@dataclass(frozen=True)
class StopLossResult:
    loss: torch.Tensor
    stop_probability: torch.Tensor
    top1_token_id: int
    top1_is_stop: bool


def resolve_datasets(data_root: Path, requested: Sequence[str]) -> list[str]:
    available = sorted(
        path.name
        for path in data_root.iterdir()
        if path.is_dir() and (path / "metadata.jsonl").is_file()
    )
    if not available:
        raise FileNotFoundError(f"No dataset manifests found under {data_root}")
    if not requested or list(requested) == ["all"]:
        return available
    unknown = sorted(set(requested) - set(available))
    if unknown:
        raise ValueError(f"Unknown datasets {unknown}; available={available}")
    return list(requested)


def load_samples(data_root: Path, datasets: Sequence[str]) -> list[AudioSample]:
    samples: list[AudioSample] = []
    for dataset in datasets:
        dataset_dir = data_root / dataset
        manifest_path = dataset_dir / "metadata.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        with manifest_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                relative_audio = row.get("audio_path")
                prompt = row.get("prompt")
                utt_id = str(row.get("utt_id", ""))
                if not isinstance(relative_audio, str) or not relative_audio:
                    raise ValueError(f"Missing audio_path in {manifest_path}:{line_number}")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(f"Missing prompt in {manifest_path}:{line_number}")
                audio_path = (dataset_dir / relative_audio).resolve()
                if not audio_path.is_file():
                    raise FileNotFoundError(audio_path)
                samples.append(
                    AudioSample(
                        dataset=dataset,
                        utt_id=utt_id or audio_path.stem,
                        audio_path=audio_path,
                        prompt=prompt.strip(),
                    )
                )
    if not samples:
        raise ValueError("The selected manifests contain no samples")
    return samples


def balanced_limit(samples: Sequence[AudioSample], limit: int | None, seed: int) -> list[AudioSample]:
    if limit is None or limit >= len(samples):
        return list(samples)
    if limit <= 0:
        raise ValueError("limit must be positive")

    grouped: dict[str, list[AudioSample]] = {}
    for sample in samples:
        grouped.setdefault(sample.dataset, []).append(sample)
    rng = random.Random(seed)
    for group in grouped.values():
        rng.shuffle(group)

    selected: list[AudioSample] = []
    dataset_names = sorted(grouped)
    cursor = 0
    while len(selected) < limit:
        made_progress = False
        for dataset in dataset_names:
            group = grouped[dataset]
            if cursor < len(group):
                selected.append(group[cursor])
                made_progress = True
                if len(selected) == limit:
                    break
        if not made_progress:
            break
        cursor += 1
    return selected


class ShuffledSampleStream:
    def __init__(self, samples: Sequence[AudioSample], seed: int) -> None:
        if not samples:
            raise ValueError("samples must not be empty")
        self.samples = list(samples)
        self.rng = random.Random(seed)
        self.order: list[int] = []
        self.cursor = 0

    def next(self) -> AudioSample:
        if self.cursor >= len(self.order):
            self.order = list(range(len(self.samples)))
            self.rng.shuffle(self.order)
            self.cursor = 0
        index = self.order[self.cursor]
        self.cursor += 1
        return self.samples[index]


def read_audio_crop(
    path: Path,
    *,
    max_clean_samples: int | None,
    rng: random.Random,
) -> torch.Tensor:
    waveform, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if int(sample_rate) != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz audio at {path}, got {sample_rate}")
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.size == 0:
        raise ValueError(f"Empty audio file: {path}")
    if not np.all(np.isfinite(waveform)):
        raise ValueError(f"Non-finite samples in {path}")
    if max_clean_samples is not None and waveform.size > max_clean_samples:
        start = rng.randrange(0, waveform.size - max_clean_samples + 1)
        waveform = waveform[start : start + max_clean_samples]
    return torch.from_numpy(waveform.copy())


def first_stop_loss(logits: torch.Tensor, stop_token_ids: Sequence[int]) -> StopLossResult:
    if logits.ndim != 1:
        raise ValueError(f"Expected one logit vector, got shape={tuple(logits.shape)}")
    if not stop_token_ids:
        raise ValueError("stop_token_ids must not be empty")
    stop_ids = torch.tensor(list(stop_token_ids), device=logits.device, dtype=torch.long)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    stop_log_probability = torch.logsumexp(log_probs.index_select(0, stop_ids), dim=0)
    top1_token_id = int(torch.argmax(logits).item())
    return StopLossResult(
        loss=-stop_log_probability,
        stop_probability=stop_log_probability.exp(),
        top1_token_id=top1_token_id,
        top1_is_stop=top1_token_id in set(stop_token_ids),
    )


def freeze_module(module: torch.nn.Module) -> None:
    module.eval()
    module.requires_grad_(False)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def append_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_prefix_artifacts(
    output_dir: Path,
    prefix: torch.Tensor,
    *,
    checkpoint: dict[str, object],
    label: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix_np = prefix.detach().float().cpu().numpy().astype(np.float32)
    np.save(output_dir / f"prefix_{label}.npy", prefix_np, allow_pickle=False)
    sf.write(output_dir / f"prefix_{label}.wav", prefix_np, SAMPLE_RATE, subtype="PCM_16")
    torch.save(checkpoint, output_dir / f"checkpoint_{label}.pt")

