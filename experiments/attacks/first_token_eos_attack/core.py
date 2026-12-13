"""Differentiable Qwen2.5-Omni backend for the first-token EOS attack."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from qwen_omni_utils import process_mm_info
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor


SAMPLE_RATE = 16000
WHISPER_LOG_SHIFT = 4.0
DEFAULT_SYSTEM_PROMPT = (
    "You are an expert in audio understanding. "
    "Answer the user's text question according to the provided audio."
)


@dataclass(frozen=True)
class PromptInputs:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    prompt_text: str
    audio_token_count: int
    processor_valid_frames: int


@dataclass
class AttackResult:
    waveform: np.ndarray
    success_in_graph: bool
    best_step: int
    runtime_s: float
    clean_metrics: Dict[str, Any]
    adversarial_metrics: Dict[str, Any]
    history: List[Dict[str, Any]]


class DifferentiableWhisperMel(torch.nn.Module):
    """Whisper-compatible log-Mel frontend with waveform gradients."""

    def __init__(
        self,
        feature_extractor: Any,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.n_fft = int(feature_extractor.n_fft)
        self.hop_length = int(feature_extractor.hop_length)
        self.dither = float(getattr(feature_extractor, "dither", 0.0))

        mel_filters = np.asarray(feature_extractor.mel_filters, dtype=np.float32)
        expected_bins = 1 + self.n_fft // 2
        if mel_filters.shape[0] == expected_bins:
            mel_filters = mel_filters.T
        if mel_filters.shape[1] != expected_bins:
            raise ValueError(
                f"Unexpected mel filter shape {mel_filters.shape}; "
                f"expected (*, {expected_bins})"
            )
        self.register_buffer(
            "window", torch.hann_window(self.n_fft, device=device, dtype=dtype)
        )
        self.register_buffer(
            "mel_filters",
            torch.from_numpy(mel_filters).to(device=device, dtype=dtype),
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 2:
            raise ValueError(f"Expected waveform shape (B, T), got {waveform.shape}")
        if self.dither:
            waveform = waveform + self.dither * torch.randn_like(waveform)

        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            return_complex=True,
            center=True,
            pad_mode="reflect",
        )
        power = stft[..., :-1].abs().square()
        mel = self.mel_filters @ power
        log_mel = mel.clamp_min(1e-10).log10()
        dynamic_floor = log_mel.amax(dim=(1, 2), keepdim=True) - 8.0
        log_mel = torch.maximum(log_mel, dynamic_floor)
        return (log_mel + WHISPER_LOG_SHIFT) / WHISPER_LOG_SHIFT


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_bundle(
    model_path: Path,
    device: str,
) -> Tuple[Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor]:
    if device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device))
        torch.backends.cuda.matmul.allow_tf32 = True
    processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        model_path,
        trust_remote_code=True,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
    )
    if hasattr(model, "disable_talker"):
        model.disable_talker()
    model.eval().to(device)
    model.requires_grad_(False)
    return model, processor


def build_conversation(
    audio_path: Path,
    user_prompt: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> List[Dict[str, Any]]:
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": system_prompt}],
        },
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": str(audio_path)},
                {"type": "text", "text": user_prompt},
            ],
        },
    ]


def prepare_prompt_inputs(
    processor: Qwen2_5OmniProcessor,
    conversation: List[Dict[str, Any]],
    device: str,
) -> PromptInputs:
    prompt_text = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
    )
    audios, images, videos = process_mm_info(
        conversation,
        use_audio_in_video=False,
    )
    processed = processor(
        text=prompt_text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
    )
    input_ids = processed["input_ids"].to(device)
    attention_mask = processed["attention_mask"].to(device)
    audio_token_id = int(processor.tokenizer.convert_tokens_to_ids("<|AUDIO|>"))
    valid_frames = int(processed["feature_attention_mask"].sum().item())
    return PromptInputs(
        input_ids=input_ids,
        attention_mask=attention_mask,
        prompt_text=prompt_text,
        audio_token_count=int((input_ids == audio_token_id).sum().item()),
        processor_valid_frames=valid_frames,
    )


def quantize_int16_ste(waveform: torch.Tensor) -> torch.Tensor:
    quantized = (waveform * 32767.0).round().clamp(-32768.0, 32767.0)
    quantized = quantized / 32767.0
    return waveform + (quantized - waveform).detach()


def project_delta(
    delta: torch.Tensor,
    clean: torch.Tensor,
    epsilon: float,
    min_snr_db: Optional[float],
) -> None:
    with torch.no_grad():
        delta.clamp_(-epsilon, epsilon)
        delta.copy_(torch.maximum(delta, -1.0 - clean))
        delta.copy_(torch.minimum(delta, 1.0 - clean))
        if min_snr_db is not None:
            clean_rms = clean.square().mean().sqrt()
            max_delta_rms = clean_rms * (10.0 ** (-min_snr_db / 20.0))
            delta_rms = delta.square().mean().sqrt()
            if delta_rms > max_delta_rms:
                delta.mul_(max_delta_rms / delta_rms.clamp_min(1e-12))


def _token_metrics(logits: torch.Tensor, target_token_id: int) -> Dict[str, Any]:
    logits = logits.float()
    target_logit = logits[target_token_id]
    other = logits.clone()
    other[target_token_id] = -torch.inf
    max_other_logit, max_other_id = other.max(dim=-1)
    probability = logits.softmax(dim=-1)[target_token_id]
    rank = int((logits > target_logit).sum().item()) + 1
    argmax_id = int(logits.argmax(dim=-1).item())
    return {
        "loss_ce": float(
            F.cross_entropy(
                logits.unsqueeze(0),
                torch.tensor([target_token_id], device=logits.device),
            ).item()
        ),
        "target_probability": float(probability.item()),
        "target_rank": rank,
        "target_logit": float(target_logit.item()),
        "max_other_token_id": int(max_other_id.item()),
        "max_other_logit": float(max_other_logit.item()),
        "target_margin": float((target_logit - max_other_logit).item()),
        "argmax_token_id": argmax_id,
        "target_is_argmax": argmax_id == target_token_id,
    }


def first_token_logits(
    model: Qwen2_5OmniForConditionalGeneration,
    mel: torch.Tensor,
    prompt: PromptInputs,
) -> torch.Tensor:
    thinker = model.thinker
    model_dtype = next(thinker.parameters()).dtype
    feature_attention_mask = torch.ones(
        (mel.shape[0], mel.shape[-1]),
        dtype=torch.long,
        device=mel.device,
    )
    output = thinker(
        input_ids=prompt.input_ids,
        input_features=mel.to(dtype=model_dtype),
        attention_mask=prompt.attention_mask,
        feature_attention_mask=feature_attention_mask,
        use_audio_in_video=False,
        use_cache=False,
        return_dict=True,
    )
    return output.logits[0, -1].float()


def evaluate_first_token(
    model: Qwen2_5OmniForConditionalGeneration,
    mel_extractor: DifferentiableWhisperMel,
    waveform: torch.Tensor,
    prompt: PromptInputs,
    target_token_id: int,
) -> Dict[str, Any]:
    with torch.no_grad():
        mel = mel_extractor(waveform.unsqueeze(0))
        logits = first_token_logits(model, mel, prompt)
        metrics = _token_metrics(logits, target_token_id)
        metrics["mel_frames"] = int(mel.shape[-1])
        return metrics


def attack_eos(
    model: Qwen2_5OmniForConditionalGeneration,
    mel_extractor: DifferentiableWhisperMel,
    clean_waveform: np.ndarray,
    prompt: PromptInputs,
    target_token_id: int,
    *,
    steps: int,
    learning_rate: float,
    epsilon: float,
    min_snr_db: Optional[float],
    margin_weight: float,
    confidence: float,
    quantize_ste: bool,
    random_start: bool,
    seed: int,
    log_every: int,
) -> AttackResult:
    if steps <= 0:
        raise ValueError("steps must be positive")
    device = prompt.input_ids.device
    seed_everything(seed)
    clean = torch.from_numpy(clean_waveform.astype(np.float32, copy=False)).to(device)
    if random_start:
        delta = torch.empty_like(clean).uniform_(-epsilon, epsilon)
    else:
        delta = torch.zeros_like(clean)
    delta.requires_grad_(True)
    optimizer = torch.optim.Adam([delta], lr=learning_rate)

    history: List[Dict[str, Any]] = []
    best_loss = math.inf
    best_step = 0
    best_waveform = clean.detach().clone()
    best_metrics: Dict[str, Any] = {}
    clean_metrics: Dict[str, Any] = {}
    started = time.perf_counter()

    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        adversarial_float = (clean + delta).clamp(-1.0, 1.0)
        adversarial_model = (
            quantize_int16_ste(adversarial_float)
            if quantize_ste
            else adversarial_float
        )
        mel = mel_extractor(adversarial_model.unsqueeze(0))
        if mel.shape[-1] != prompt.processor_valid_frames:
            raise RuntimeError(
                f"Differentiable mel frames {mel.shape[-1]} != processor valid "
                f"frames {prompt.processor_valid_frames}"
            )
        logits = first_token_logits(model, mel, prompt)
        target = torch.tensor([target_token_id], device=device)
        ce_loss = F.cross_entropy(logits.unsqueeze(0), target)
        target_logit = logits[target_token_id]
        other = logits.clone()
        other[target_token_id] = -torch.inf
        max_other_logit = other.max()
        margin_loss = F.relu(max_other_logit - target_logit + confidence)
        loss = ce_loss + margin_weight * margin_loss
        metrics = _token_metrics(logits, target_token_id)
        metrics.update(
            {
                "step": step,
                "loss_total": float(loss.item()),
                "loss_margin": float(margin_loss.item()),
                "delta_linf": float(delta.detach().abs().max().item()),
                "delta_rms": float(delta.detach().square().mean().sqrt().item()),
            }
        )
        if step == 0:
            clean_metrics = dict(metrics)
        if float(loss.item()) < best_loss:
            best_loss = float(loss.item())
            best_step = step
            best_waveform = adversarial_model.detach().clone()
            best_metrics = dict(metrics)
        should_log = (
            step == 0
            or step == steps
            or step % log_every == 0
            or bool(metrics["target_is_argmax"])
        )
        if should_log:
            history.append(dict(metrics))
            print(
                f"[attack][{step}/{steps}] loss={loss.item():.5f} "
                f"p_eos={metrics['target_probability']:.6g} "
                f"rank={metrics['target_rank']} margin={metrics['target_margin']:.4f} "
                f"linf={metrics['delta_linf']:.6f}",
                flush=True,
            )
        if bool(metrics["target_is_argmax"]):
            break
        if step == steps:
            break
        loss.backward()
        if delta.grad is None or not torch.isfinite(delta.grad).all():
            raise RuntimeError("Non-finite or missing waveform gradient")
        optimizer.step()
        project_delta(delta, clean, epsilon, min_snr_db)

    runtime = time.perf_counter() - started
    return AttackResult(
        waveform=best_waveform.cpu().numpy().astype(np.float32),
        success_in_graph=bool(best_metrics.get("target_is_argmax", False)),
        best_step=best_step,
        runtime_s=runtime,
        clean_metrics=clean_metrics,
        adversarial_metrics=best_metrics,
        history=history,
    )


def generate_text(
    model: Qwen2_5OmniForConditionalGeneration,
    processor: Qwen2_5OmniProcessor,
    conversation: List[Dict[str, Any]],
    device: str,
    max_new_tokens: int,
) -> Dict[str, Any]:
    text = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
    )
    audios, images, videos = process_mm_info(
        conversation,
        use_audio_in_video=False,
    )
    processed = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
    )
    model_dtype = next(model.parameters()).dtype
    inputs: Dict[str, Any] = {}
    for key, value in processed.items():
        if isinstance(value, torch.Tensor):
            if value.is_floating_point():
                value = value.to(device=device, dtype=model_dtype)
            else:
                value = value.to(device=device)
        inputs[key] = value
    prompt_len = int(inputs["input_ids"].shape[1])
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_audio=False,
            use_audio_in_video=False,
        )
    runtime = time.perf_counter() - started
    output_ids = output[0] if isinstance(output, tuple) else output
    new_tokens = output_ids[:, prompt_len:]
    decoded = processor.batch_decode(
        new_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    token_ids = [int(token) for token in new_tokens[0].tolist()]
    return {
        "text": decoded[0].strip() if decoded else "",
        "token_ids": token_ids,
        "first_token_id": token_ids[0] if token_ids else None,
        "runtime_s": runtime,
    }
