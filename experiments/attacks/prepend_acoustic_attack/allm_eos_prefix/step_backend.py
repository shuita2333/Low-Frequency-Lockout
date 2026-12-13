from __future__ import annotations

import sys
from typing import Any

import torch

from .common import PROJECT_ROOT, freeze_module
from .mel import DifferentiableStepMel


class StepAudio2Backend:
    def __init__(self, device: str) -> None:
        self.device = torch.device(device)
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from model_infer import step_audio_2_local as local_module

        bundle = local_module.load_model(device=device)
        self.wrapper: Any = bundle["model"]
        self.model: torch.nn.Module = self.wrapper.llm
        self.tokenizer: Any = self.wrapper.llm_tokenizer
        freeze_module(self.model)
        self.mel = DifferentiableStepMel(self.device).to(self.device)

        stop_id = int(self.tokenizer.convert_tokens_to_ids("<|EOT|>"))
        if stop_id != 151665 or int(self.wrapper.eos_token_id) != stop_id:
            raise RuntimeError(
                f"Unexpected Step-Audio-2 stop token: tokenizer={stop_id}, wrapper={self.wrapper.eos_token_id}"
            )
        self.stop_token_ids = (stop_id,)
        self.stop_token_names = ("<|EOT|>",)

    @staticmethod
    def _audio_token_count(feature_frames: int) -> int:
        encoder_frames = (feature_frames - 2 + 1) // 2 // 2
        return (encoder_frames + 2 - 3) // 2 + 1

    def _prompt_inputs(self, prompt: str, audio_token_count: int) -> tuple[torch.Tensor, torch.Tensor]:
        if audio_token_count <= 0:
            raise ValueError(f"Invalid Step-Audio-2 audio token count: {audio_token_count}")
        segments = [
            "<|BOT|>system\nYou are an expert in audio understanding. Answer the user's text question according to the provided audio.<|EOT|>",
            "<|BOT|>human\n",
            "<audio_start>" + "<audio_patch>" * audio_token_count + "<audio_end>",
            prompt,
            "<|EOT|>",
            "<|BOT|>assistant\n",
        ]
        token_parts = [
            self.tokenizer(text=segment, return_tensors="pt", padding=True)["input_ids"]
            for segment in segments
        ]
        input_ids = torch.cat(token_parts, dim=-1).long().to(self.device)
        attention_mask = torch.ones_like(input_ids)
        return input_ids, attention_mask

    def first_token_logits(self, waveform: torch.Tensor, prompt: str) -> torch.Tensor:
        mel, feature_lengths = self.mel(waveform.unsqueeze(0))
        input_ids, attention_mask = self._prompt_inputs(
            prompt,
            self._audio_token_count(int(mel.shape[-1])),
        )
        model_dtype = next(self.model.encoder.parameters()).dtype
        outputs = self.model(
            input_ids=input_ids,
            wavs=mel.to(dtype=model_dtype),
            wav_lens=feature_lengths.to(dtype=torch.long),
            attention_mask=attention_mask,
        )
        return outputs.logits[0, -1].float()
