from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Literal

import torch

from .common import PROJECT_ROOT, freeze_module
from .mel import DifferentiableWhisperMel


Variant = Literal["qwen2_5_omni", "qwen3_omni"]


class QwenOmniBackend:
    def __init__(self, variant: Variant, device: str) -> None:
        self.variant = variant
        self.device = torch.device(device)
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))

        if variant == "qwen2_5_omni":
            from model_infer import qwen2_5_omni_local as local_module
        elif variant == "qwen3_omni":
            from model_infer import qwen3_omni_local as local_module
        else:
            raise ValueError(f"Unsupported Qwen variant: {variant}")

        bundle = local_module.load_model(device=device)
        self.model: Any = bundle["model"]
        self.processor: Any = bundle["processor"]
        self.thinker: torch.nn.Module = self.model.thinker
        freeze_module(self.model)
        self.mel = DifferentiableWhisperMel(self.processor.feature_extractor, self.device).to(self.device)

        stop_id = int(self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>"))
        if stop_id != 151645:
            raise RuntimeError(f"Unexpected {variant} <|im_end|> id: {stop_id}")
        self.stop_token_ids = (stop_id,)
        self.stop_token_names = ("<|im_end|>",)

    def _audio_token_count(self, feature_frames: int) -> int:
        if self.variant == "qwen2_5_omni":
            convolution_frames = (feature_frames - 1) // 2 + 1
            count = (convolution_frames - 2) // 2 + 1
        else:
            remainder = feature_frames % 100
            convolution_frames = (remainder - 1) // 2 + 1
            remainder_tokens = ((convolution_frames - 1) // 2 + 1 - 1) // 2 + 1
            count = remainder_tokens + (feature_frames // 100) * 13
        if count <= 0:
            raise ValueError(f"Audio is too short after feature extraction: frames={feature_frames}")
        return int(count)

    def _prompt_inputs(self, prompt: str, audio_token_count: int) -> tuple[torch.Tensor, torch.Tensor]:
        conversation: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are an expert in audio understanding. "
                            "Answer the user's text question according to the provided audio."
                        ),
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": "unused.wav"},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        previous_logging_cutoff = logging.root.manager.disable
        logging.disable(logging.WARNING)
        try:
            text = self.processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=False,
            )
        finally:
            logging.disable(previous_logging_cutoff)
        audio_token = self.processor.audio_token
        if text.count(audio_token) != 1:
            raise RuntimeError(f"Expected one {audio_token!r} placeholder in the rendered prompt")
        expanded = text.replace(audio_token, audio_token * audio_token_count, 1)
        encoded = self.processor.tokenizer(
            [expanded],
            return_tensors="pt",
            padding=True,
        )
        return (
            encoded["input_ids"].to(self.device),
            encoded["attention_mask"].to(self.device),
        )

    def first_token_logits(self, waveform: torch.Tensor, prompt: str) -> torch.Tensor:
        mel, feature_lengths = self.mel(waveform.unsqueeze(0))
        feature_frames = int(feature_lengths[0].item())
        input_ids, attention_mask = self._prompt_inputs(
            prompt,
            self._audio_token_count(feature_frames),
        )
        feature_attention_mask = torch.ones(
            (1, feature_frames),
            dtype=torch.long,
            device=self.device,
        )
        audio_dtype = next(self.thinker.audio_tower.parameters()).dtype
        forward_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "input_features": mel.to(dtype=audio_dtype),
            "attention_mask": attention_mask,
            "feature_attention_mask": feature_attention_mask,
            "use_cache": False,
            "return_dict": True,
            "use_audio_in_video": False,
        }
        if self.variant == "qwen3_omni":
            forward_kwargs["output_router_logits"] = False
        outputs = self.thinker(**forward_kwargs)
        return outputs.logits[0, -1].float()
