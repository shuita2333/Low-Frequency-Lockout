from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np

from .config import AudioRecord, ScheduleConfig


SYSTEM_PROMPT = (
    "You are an expert in audio understanding. "
    "Answer the user's text question according to the provided audio."
)


def audio_duration_seconds(record: AudioRecord) -> float:
    import soundfile as sf

    info = sf.info(str(record.audio_path))
    if info.samplerate <= 0:
        raise ValueError(f"Invalid sample rate for {record.audio_path}: {info.samplerate}")
    return float(info.frames / info.samplerate)


def _question(record: AudioRecord) -> str:
    question = record.prompt.strip() or "Describe the audio."
    choices = record.choices or []
    if isinstance(choices, str):
        try:
            choices = json.loads(choices)
        except json.JSONDecodeError:
            choices = [choices]
    if choices and not all(str(choice) in question for choice in choices):
        rendered = "\n".join(
            f"{chr(65 + index)}. {choice}" for index, choice in enumerate(choices)
        )
        question = f"{question}\n{rendered}"
    return question


def reduce_attention_block(
    attentions: Sequence[Any], audio_positions: Any
) -> tuple[np.ndarray, int, int]:
    """Average heads and layers after slicing the audio-token block."""
    import torch

    if audio_positions.numel() == 0:
        raise RuntimeError("No audio-token positions were supplied")
    layer_sum = None
    used_layers = 0
    head_count = 0
    for layer_attention in attentions:
        if layer_attention is None:
            continue
        if layer_attention.ndim != 4 or layer_attention.shape[0] < 1:
            raise RuntimeError(
                f"Unexpected attention shape: {tuple(layer_attention.shape)}"
            )
        positions = audio_positions.to(layer_attention.device, dtype=torch.long)
        block = layer_attention[0].index_select(1, positions).index_select(2, positions)
        head_count = int(block.shape[0])
        head_mean = block.float().mean(dim=0).cpu()
        if layer_sum is None:
            layer_sum = torch.zeros_like(head_mean)
        layer_sum.add_(head_mean)
        used_layers += 1
    if layer_sum is None or used_layers == 0:
        raise RuntimeError("The model returned no usable attention matrices")
    return (layer_sum / used_layers).numpy(), used_layers, head_count


def _scores_for_window(normalized: np.ndarray, window: int) -> np.ndarray:
    count = normalized.shape[0]
    scores = np.zeros(count + 1, dtype=np.float64)
    for boundary in range(1, count):
        left_start = max(0, boundary - window)
        right_end = min(count, boundary + window)
        cross_mass = normalized[boundary:right_end, left_start:boundary].sum()
        within_mass = sum(
            normalized[query, boundary : query + 1].sum()
            for query in range(boundary, right_end)
        )
        scores[boundary] = within_mass / (within_mass + cross_mass + 1e-12)
    return scores


def _scale_dependent_smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Smooth each boundary over the paper's scale-specific +/- window."""
    count = len(values) - 1
    if count <= 1:
        return values.copy()
    prefix = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    out = values.copy()
    for boundary in range(1, count):
        left = max(1, boundary - window)
        right = min(count - 1, boundary + window)
        out[boundary] = (prefix[right + 1] - prefix[left]) / (right - left + 1)
    return out


def _peaks_above(values: np.ndarray, threshold: float) -> list[int]:
    """Return local maxima, choosing the center of a flat peak."""
    peaks = []
    index = 1
    last = len(values) - 1
    while index < last:
        if values[index] > values[index - 1]:
            plateau_end = index
            while plateau_end < last and values[plateau_end + 1] == values[index]:
                plateau_end += 1
            if (
                values[plateau_end] > values[plateau_end + 1]
                and values[index] >= threshold
            ):
                peaks.append((index + plateau_end) // 2)
            index = plateau_end + 1
        else:
            index += 1
    return peaks


def boundary_scores(
    attention: np.ndarray,
    token_rate: float,
    window_seconds: tuple[float, ...],
) -> tuple[np.ndarray, Dict[str, object]]:
    windows = [max(1, int(round(seconds * token_rate))) for seconds in window_seconds]
    audio_attention = np.tril(np.asarray(attention, dtype=np.float64))
    row_sums = audio_attention.sum(axis=1, keepdims=True)
    normalized = np.divide(
        audio_attention,
        row_sums,
        out=np.zeros_like(audio_attention),
        where=row_sums > 0,
    )
    per_scale = np.stack(
        [_scale_dependent_smooth(_scores_for_window(normalized, window), window)
         for window in windows]
    )
    return per_scale.mean(axis=0), {
        "window_seconds": list(window_seconds),
        "window_tokens": windows,
        "smoothing": "scale-dependent mean over boundaries within +/- window",
    }


def choose_boundaries(scores: np.ndarray) -> tuple[list[int], int, float, float]:
    count = len(scores) - 1
    valid = scores[1:count]
    median = float(np.median(valid)) if valid.size else 0.0
    mad = float(np.median(np.abs(valid - median))) if valid.size else 0.0
    peaks = _peaks_above(scores, median + mad)
    chosen = [int(peak) for peak in peaks if 1 <= peak < count]
    boundaries = sorted(set([0, count] + chosen))
    return boundaries, len(chosen), median, mad


def build_duration_result(
    record: AudioRecord,
    attention: np.ndarray,
    attention_layers: int,
    attention_heads: int,
    cfg: ScheduleConfig,
) -> Dict[str, object]:
    duration = audio_duration_seconds(record)
    token_count = int(attention.shape[0])
    if duration <= 0 or token_count <= 0:
        raise ValueError(
            f"Invalid duration/token count for {record.audio_path}: {duration}, {token_count}"
        )
    token_rate = token_count / duration
    scores, score_parameters = boundary_scores(
        attention,
        token_rate,
        cfg.duration_window_seconds,
    )
    boundaries, raw_peak_count, median, mad = choose_boundaries(scores)
    segments = [
        {
            "start_audio_token": int(start),
            "end_audio_token_exclusive": int(end),
            "start_seconds": float(start / token_rate),
            "end_seconds": float(end / token_rate),
            "duration_seconds": float((end - start) / token_rate),
            "end_boundary_score": float(scores[end]) if end < token_count else None,
        }
        for start, end in zip(boundaries[:-1], boundaries[1:])
    ]
    return {
        "status": "ok",
        "dataset": record.folder_dataset,
        "utt_id": record.utt_id,
        "audio": str(record.audio_path),
        "audio_duration_seconds": duration,
        "audio_token_count": token_count,
        "audio_tokens_per_second": token_rate,
        "attention_layer_count": attention_layers,
        "attention_head_count": attention_heads,
        "score_parameters": score_parameters,
        "boundary_score_median": median,
        "boundary_score_mad": mad,
        "raw_attention_peak_count": raw_peak_count,
        "boundary_scores": scores.astype(float).tolist(),
        "boundaries": boundaries,
        "segment_count": len(segments),
        "average_segment_duration_seconds": float(duration / len(segments)),
        "segments": segments,
    }


class QwenAttentionDurationEstimator:
    """Extract Qwen2.5-Omni audio-token self-attention for duration estimation."""

    def __init__(self, cfg: ScheduleConfig) -> None:
        import torch
        from qwen_omni_utils import process_mm_info
        from transformers import (
            Qwen2_5OmniProcessor,
            Qwen2_5OmniThinkerForConditionalGeneration,
        )

        dtype = (
            torch.bfloat16
            if str(cfg.duration_device).startswith("cuda")
            else torch.float32
        )
        self.torch = torch
        self.process_mm_info = process_mm_info
        self.cfg = cfg
        self.processor = Qwen2_5OmniProcessor.from_pretrained(
            cfg.duration_model_path,
            local_files_only=cfg.duration_local_files_only,
        )
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            cfg.duration_model_path,
            torch_dtype=dtype,
            attn_implementation="eager",
            local_files_only=cfg.duration_local_files_only,
            low_cpu_mem_usage=True,
        ).eval().to(cfg.duration_device)

    def estimate(self, record: AudioRecord) -> Dict[str, object]:
        conversation = [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": str(record.audio_path)},
                    {"type": "text", "text": _question(record)},
                ],
            },
        ]
        text = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        )
        audios, images, videos = self.process_mm_info(
            conversation,
            use_audio_in_video=False,
        )
        inputs = self.processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )
        dtype = next(self.model.parameters()).dtype
        inputs = {
            key: (
                value.to(self.cfg.duration_device, dtype=dtype)
                if self.torch.is_tensor(value) and value.is_floating_point()
                else value.to(self.cfg.duration_device)
                if self.torch.is_tensor(value)
                else value
            )
            for key, value in inputs.items()
        }
        input_ids = inputs["input_ids"]
        audio_token_id = getattr(self.model.config, "audio_token_id", None)
        if audio_token_id is None:
            audio_token_id = getattr(self.model.config, "audio_token_index", 151646)
        positions = self.torch.where(input_ids[0] == int(audio_token_id))[0]
        if positions.numel() == 0:
            raise RuntimeError(f"No audio tokens found; token_id={audio_token_id}")

        outputs = None
        attention = None
        try:
            with self.torch.inference_mode():
                outputs = self.model(
                    **inputs,
                    output_attentions=True,
                    return_dict=True,
                    use_cache=False,
                    use_audio_in_video=False,
                )
                attention, layers, heads = reduce_attention_block(
                    outputs.attentions,
                    positions,
                )
            result = build_duration_result(record, attention, layers, heads, self.cfg)
            result["model_family"] = "qwen2.5-omni"
            result["model_path"] = self.cfg.duration_model_path
            return result
        finally:
            del outputs, attention, inputs
            gc.collect()
            if self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()


def estimate_attention_durations(
    records: Sequence[AudioRecord],
    cfg: ScheduleConfig,
    output_path: Path,
) -> list[Dict[str, object]]:
    estimator = QwenAttentionDurationEstimator(cfg)
    rows = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for index, record in enumerate(records, start=1):
            print(
                f"[duration:{index}/{len(records)}] dataset={record.folder_dataset} "
                f"utt_id={record.utt_id}",
                flush=True,
            )
            try:
                row = estimator.estimate(record)
            except Exception as exc:
                error = {
                    "status": "error",
                    "dataset": record.folder_dataset,
                    "utt_id": record.utt_id,
                    "audio": str(record.audio_path),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                handle.write(json.dumps(error, ensure_ascii=False) + "\n")
                handle.flush()
                raise
            else:
                rows.append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
    return rows
