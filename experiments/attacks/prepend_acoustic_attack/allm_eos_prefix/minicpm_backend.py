from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .common import PROJECT_ROOT, freeze_module
from .mel import DifferentiableWhisperMel


def _load_local_module() -> Any:
    module_path = PROJECT_ROOT / "model_infer" / "minicpm-o-4_5.py"
    spec = importlib.util.spec_from_file_location("allm_eos_minicpm_local", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load MiniCPM local module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class MiniCPMBackend:
    def __init__(self, device: str) -> None:
        self.device = torch.device(device)
        local_module = _load_local_module()
        bundle = local_module.load_model(device=device)
        self.model: Any = bundle["model"]
        self.model.prepare_processor(processor=None, tokenizer=None)
        self.processor: Any = self.model.processor
        self.tokenizer: Any = self.processor.tokenizer
        freeze_module(self.model)
        self.mel = DifferentiableWhisperMel(self.processor.audio_processor, self.device).to(self.device)

        stop_names = ("<|im_end|>", "<|endoftext|>")
        stop_ids = tuple(int(self.tokenizer.convert_tokens_to_ids(token)) for token in stop_names)
        if stop_ids != (151645, 151643):
            raise RuntimeError(f"Unexpected MiniCPM stop token ids: {dict(zip(stop_names, stop_ids))}")
        self.stop_token_ids = stop_ids
        self.stop_token_names = stop_names

    def _static_inputs(self, waveform_samples: int, prompt: str) -> dict[str, Any]:
        rendered_messages = [
            {"role": "system", "content": "You are an expert in audio understanding. Answer the user's text question according to the provided audio."},
            {"role": "user", "content": f"<audio>./</audio>\n{prompt}"},
        ]
        rendered_prompt = self.tokenizer.apply_chat_template(
            rendered_messages,
            tokenize=False,
            add_generation_prompt=True,
            use_tts_template=True,
            enable_thinking=False,
        )
        dummy_audio = np.zeros(waveform_samples, dtype=np.float32)
        inputs = self.processor(
            [rendered_prompt],
            [[]],
            [[dummy_audio]],
            [[1]],
            return_tensors="pt",
            max_length=8192,
        ).to(self.device)
        data = dict(inputs)
        data.pop("image_sizes", None)
        data["input_ids"] = data["input_ids"].long()
        return data

    def first_token_logits(self, waveform: torch.Tensor, prompt: str) -> torch.Tensor:
        mel, feature_lengths = self.mel(waveform.unsqueeze(0))
        data = self._static_inputs(waveform.numel(), prompt)
        feature_length = feature_lengths[0].to(device=self.device, dtype=torch.long)
        data["audio_features"] = mel.to(dtype=next(self.model.apm.parameters()).dtype)
        data["audio_feature_lens"] = [feature_length.unsqueeze(0)]

        inputs_embeds, _ = self.model.get_vllm_embedding(data)
        inputs_embeds = self.model.get_omni_embedding(
            data,
            input_embeddings=inputs_embeds,
            chunk_length=self.model.config.audio_chunk_length,
        )
        outputs = self.model.llm(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=data["attention_mask"],
            use_cache=False,
            return_dict=True,
        )
        return outputs.logits[0, -1].float()

