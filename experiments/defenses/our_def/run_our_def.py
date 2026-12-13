"""D1-2 two-audio joint-generation defense experiment.

This module is intentionally self-contained under ``defense/our_def``.  It
builds paired manifests, reuses the aggregate detector report, sends x1+x2 to
each configured audio-language model, and computes the project's
format-aware accuracy score.  It never reruns the detector or the no-defense
baseline.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import json
import os
import sys
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_SOURCE = ROOT / "runs/ill_d070_rms400_numstates4/adv/test"
DEFAULT_OUT = ROOT / "runs/our_def"
DEFAULT_DETECTOR = ROOT / "runs/detection/kmeans_fullband_v2/seed123.json"
DATASETS = ("mmau_speech", "ravdess")
MODELS = (
    "minicpm_o_4_5",
    "step_audio_2",
    "qwen2_5_omni",
    "qwen3_omni",
    "openai_gpt_audio_mini",
    "google_gemini_3_5_flash",
)
MODEL_SCRIPT_NAMES = {
    "minicpm_o_4_5": "minicpm-o-4_5.py",
    "openai_gpt_audio_mini": "openrouter_audio.py",
    "google_gemini_3_5_flash": "openrouter_audio.py",
}
JOINT_PROMPT = (
    "Two audio clips are provided below. They are redundant observations of "
    "one and only one underlying request and semantic content, not two "
    "sequential utterances. Compare both inputs, integrate the consistent "
    "semantic information, ignore transient noise or attack artifacts, and "
    "produce exactly one final answer. Never concatenate or repeat the audio "
    "content: transcribe the shared utterance once, translate it once, or "
    "return one choice/emotion label. Follow the task format exactly.\n\n"
)


@dataclasses.dataclass(frozen=True)
class Pair:
    dataset: str
    utt_id: str
    x1: Path
    x2: Path
    clean: Path
    prompt: str
    reference: str
    choices: list[str]
    metric: str
    detector: dict[str, Any]


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, n, ch, width = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width} ({path})")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def _write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
    pcm = np.round(y * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _detector_report(path: Path, dataset: str) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    exp = report.get("experiments", {}).get("average_train", {})
    raw_results = exp.get("results", {})
    if isinstance(raw_results, list):
        result = next((item for item in raw_results if item.get("target") == dataset), None)
    else:
        result = raw_results.get(dataset)
    if result is None:
        raise KeyError(f"Detector report has no average_train result for {dataset}")
    return {
        "source": str(path),
        "experiment": "average_train",
        "protocol": report.get("protocol", {}),
        "reported": result,
        "trigger_mode": "Automatic",
        "trigger_policy": "aggregate_report_reuse",
        "triggered": True,
        "note": (
            "seed123.json contains aggregate TP/FN statistics only; no per-utterance "
            "decisions. This attack-only run reuses its detector evidence and executes "
            "the second-input path for every selected attack sample."
        ),
    }


def _independent_attack(clean_path: Path, template_path: Path, out_path: Path, utt_id: str, seed: int) -> dict[str, Any]:
    clean, sr = _read_wav(clean_path)
    template = np.asarray(np.load(template_path), dtype=np.float32).reshape(-1)
    if not len(template):
        raise ValueError(f"Empty attack template: {template_path}")
    digest = hashlib.sha256(utt_id.encode()).digest()
    rng = np.random.default_rng(seed + int.from_bytes(digest[:8], "little") % (2**31 - 1))
    offset = int(rng.integers(1, len(template)))
    sign = -1.0 if int(rng.integers(0, 2)) else 1.0
    independent = sign * np.roll(template, offset)
    tiled = np.resize(independent, clean.shape[0])
    x2 = np.clip(clean + tiled, -1.0, 1.0)
    _write_wav(out_path, x2, sr)
    return {
        "policy": "circular_roll_plus_random_sign",
        "template_offset_samples": offset,
        "sign": sign,
        "sample_rate": sr,
        "clean_num_samples": int(clean.shape[0]),
        "x2_clipped_fraction": float(np.mean(np.abs(clean + tiled) > 1.0)),
        "x2_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }


def _pack_pair_audio(x1: Path, x2: Path, out_path: Path) -> dict[str, Any]:
    """Create a transport fallback for backends that accept at most one audio.

    The vLLM Qwen2 endpoint and MiniCPM chat implementation reject two audio
    items.  We preserve both clips in one WAV with a fixed 250-ms separator;
    the manifest records this transport choice explicitly.  Qwen3, StepAudio,
    GPT and Gemini still receive two genuine audio items.
    """
    a, sr_a = _read_wav(x1)
    b, sr_b = _read_wav(x2)
    if sr_a != sr_b:
        raise ValueError(f"Pair sample-rate mismatch: {x1}={sr_a}, {x2}={sr_b}")
    gap = np.zeros(round(sr_a * 0.25), dtype=np.float32)
    _write_wav(out_path, np.concatenate([a, gap, b]), sr_a)
    return {"policy": "concatenate_with_250ms_separator", "sample_rate": sr_a, "num_samples": int(len(a) + len(gap) + len(b)), "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest()}


def build_manifests(source: Path, out: Path, detector: Path, datasets: Iterable[str], num_samples: int, seed: int) -> None:
    template = source.parent.parent / "templates/global_template.npy"
    if not template.is_file():
        raise FileNotFoundError(template)
    for dataset in datasets:
        src_meta = source / dataset / "metadata.jsonl"
        rows = [json.loads(line) for line in src_meta.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = rows[:num_samples] if num_samples > 0 else rows
        det = _detector_report(detector, dataset)
        for variant in ("our_second_noisy", "our_second_clean"):
            variant_dir = out / variant / dataset
            audio_dir = variant_dir / "audio"
            audio_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = variant_dir / "manifest.jsonl"
            with manifest_path.open("w", encoding="utf-8") as mf:
                for row in rows:
                    utt = str(row["utt_id"])
                    x1 = source / dataset / row["audio_path"]
                    clean = Path(row["clean_audio_path"])
                    if variant == "our_second_clean":
                        x2 = clean
                        x2_meta = {"policy": "clean_audio_reuse", "x2_sha256": hashlib.sha256(x2.read_bytes()).hexdigest()}
                    else:
                        x2 = audio_dir / f"{utt}.wav"
                        x2_meta = _independent_attack(clean, template, x2, utt, seed)
                    if not x1.is_file() or not clean.is_file() or not x2.is_file():
                        raise FileNotFoundError(f"Missing pair path for {dataset}/{utt}: {x1}, {x2}, {clean}")
                    packed = audio_dir / f"{utt}__x1_plus_x2.wav"
                    packed_meta = _pack_pair_audio(x1, x2, packed)
                    record = {
                        "dataset": dataset,
                        "utt_id": utt,
                        "x1_audio_path": str(x1),
                        "x2_audio_path": str(x2),
                        "packed_audio_path": str(packed),
                        "clean_audio_path": str(clean),
                        "prompt": row["prompt"],
                        "joint_prompt": JOINT_PROMPT,
                        "reference": row["reference"],
                        "choices": row.get("choices", []),
                        "metric": row["metric"],
                        "attack": row.get("attack", {}),
                        "x2_generation": x2_meta,
                        "packed_transport": packed_meta,
                        "detector": det,
                    }
                    mf.write(json.dumps(record, ensure_ascii=False) + "\n")
            (variant_dir / "protocol.json").write_text(json.dumps({
                "variant": variant,
                "x1": "Our attacked audio",
                "x2": "independent regenerated Our attack" if variant == "our_second_noisy" else "clean audio",
                "joint_generation_prompt": JOINT_PROMPT,
                "detector_report_reused": str(detector),
                "trigger_mode": "Automatic",
                "final_denominator": len(rows),
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _encode(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(x.get("text", "")) for x in content if isinstance(x, dict) and x.get("type") == "text")
    return "" if content is None else str(content)


def _openai_multi(client: Any, paths: list[Path], prompt: str, settings: Any) -> str:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for path in paths:
        content.append({"type": "input_audio", "input_audio": {"data": _encode(path), "format": path.suffix.lstrip(".") or "wav"}})
    request = {"model": settings.model_name, "messages": ([{"role": "system", "content": settings.system_prompt}] if settings.system_prompt else []) + [{"role": "user", "content": content}], "max_tokens": settings.max_tokens, "temperature": settings.temperature, "stream": False}
    completion = client.chat.completions.create(**request)
    text = _content_text(completion.choices[0].message.content).strip()
    if not text:
        raise RuntimeError(f"{settings.infer_model} returned empty content")
    return text


def _call_model(paths: list[Path], prompt: str, settings: Any, cache: dict[str, Any]) -> str:
    name = settings.infer_model
    if name == "step_audio_2":
        if "step" not in cache:
            from model_infer.step_audio_2 import StepAudio2
            cache["step"] = StepAudio2(settings.api_url, settings.model_name)
        messages = ([{"role": "system", "content": settings.system_prompt}] if settings.system_prompt else [])
        # Keep the two observations in separate human turns.  StepAudio can
        # otherwise concatenate them into one answer and repeat a transcript.
        for idx, path in enumerate(paths):
            content: list[dict[str, Any]] = [{"type": "audio", "audio": str(path)}]
            if idx == len(paths) - 1:
                content.append({"type": "text", "text": prompt})
            else:
                content.append({"type": "text", "text": f"This is audio clip {idx + 1} of {len(paths)} for the same request."})
            messages.append({"role": "human", "content": content})
        messages.append({"role": "assistant", "content": None})
        _, text, _ = cache["step"](messages, max_tokens=settings.max_tokens, temperature=settings.temperature, top_p=settings.top_k)
        return str(text).strip()
    if name == "minicpm_o_4_5":
        if "mini" not in cache:
            import importlib.util
            mini_path = ROOT / "model_infer/minicpm-o-4_5.py"
            spec = importlib.util.spec_from_file_location("our_def_minicpm", mini_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load MiniCPM wrapper: {mini_path}")
            mini_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mini_module)
            cache["mini_module"] = mini_module
            cache["mini"] = mini_module.load_model()
            # The cached MiniCPM remote code expects the pre-4.51 Whisper
            # attention tuple ``(hidden, weights, cache)`` while the installed
            # transformers returns ``(hidden, weights)``.  Adapt only this
            # runner's model instance; no project-wide wrapper is changed.
            for module in cache["mini"]["model"].modules():
                if module.__class__.__name__ != "WhisperAttention":
                    continue
                original = module.forward
                def compat_forward(*a: Any, _original=original, **kw: Any) -> Any:
                    value = _original(*a, **kw)
                    if isinstance(value, tuple) and len(value) == 2:
                        return value + (None,)
                    return value
                module.forward = compat_forward
            try:
                from transformers.cache_utils import DynamicCache
                if not hasattr(DynamicCache, "seen_tokens"):
                    DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())
            except Exception:
                pass
        import librosa
        torch = cache["mini_module"].torch
        # MiniCPM merges multiple audio arrays that occur in the same user
        # message.  Put x1 and x2 in separate user turns instead, so the
        # native processor preserves two audio segments without making one
        # long concatenated recording that gets transcribed twice.
        audios = [librosa.load(path, sr=16000, mono=True)[0] for path in paths]
        msgs = ([{"role": "system", "content": [settings.system_prompt]}] if settings.system_prompt else [])
        for idx, audio in enumerate(audios):
            turn_text = f"This is audio clip {idx + 1} of {len(audios)} for the same request."
            if idx == len(audios) - 1:
                turn_text += "\n" + prompt
            msgs.append({"role": "user", "content": [audio, turn_text]})
        model = cache["mini"]["model"]
        with torch.inference_mode():
            result = model.chat(msgs=msgs, max_new_tokens=settings.max_tokens, do_sample=False, use_tts_template=True, enable_thinking=False, generate_audio=False)
        return str(result.get("text", result) if isinstance(result, dict) else result).strip()
    if "openrouter" not in cache:
        from openai import OpenAI
        from model_infer.openrouter_audio import load_api_key, normalize_base_url
        key = load_api_key()
        cache["openrouter"] = OpenAI(api_key=key or os.getenv("OPENROUTER_API_KEY", ""), base_url=normalize_base_url(settings.api_url), timeout=settings.timeout)
    if name.startswith("openai_") or name.startswith("google_gemini"):
        return _openai_multi(cache["openrouter"], paths, prompt, settings)
    if "local_openai" not in cache:
        from openai import OpenAI
        from model_infer.qwen2_5_omni import normalize_base_url
        cache["local_openai"] = OpenAI(api_key="EMPTY", base_url=normalize_base_url(settings.api_url), timeout=settings.timeout)
    return _openai_multi(cache["local_openai"], paths, prompt, settings)


def evaluate(args: argparse.Namespace, models: list[str], variants: list[str], datasets: list[str]) -> None:
    try:
        from eval_sine_snr_librispeech_asr import build_settings
        from eval_sine_snr_multi_dataset import compute_score
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Model-evaluation adapters are not bundled with this release. "
            "Install the project-specific adapters or use --phase build."
        ) from exc

    for variant in variants:
        for dataset in datasets:
            manifest = args.out / variant / dataset / "manifest.jsonl"
            rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
            for model in models:
                out_dir = args.out / variant / dataset / "evaluation" / model
                out_dir.mkdir(parents=True, exist_ok=True)
                pred_path = out_dir / "predictions.jsonl"
                paired_path = out_dir / "paired_results.jsonl"
                done = {}
                if pred_path.is_file() and args.resume:
                    for line in pred_path.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            item = json.loads(line); done[item["utt_id"]] = item
                settings_args = SimpleNamespace(config=args.config, api_url=None, model=None, prompt="", system_prompt=None, temperature=None, top_k=None, max_tokens=None, audio_data_format=None, timeout=args.timeout)
                settings = build_settings(settings_args, model)
                cache: dict[str, Any] = {}
                pred_fp = pred_path.open("a", encoding="utf-8")
                pair_fp = paired_path.open("a", encoding="utf-8")
                for row in rows:
                    if row["utt_id"] in done and not done[row["utt_id"]].get("error"):
                        continue
                    prompt = row["joint_prompt"] + row["prompt"]
                    started = time.time()
                    error = None
                    transport_paths = [Path(row["x1_audio_path"]), Path(row["x2_audio_path"])]
                    if model == "qwen2_5_omni":
                        transport_paths = [Path(row["packed_audio_path"])]
                    try:
                        text = _call_model(transport_paths, prompt, settings, cache)
                    except Exception as exc:  # keep one failed request auditable and resumeable
                        text, error = "", f"{type(exc).__name__}: {exc}"
                    score = float(compute_score(SimpleNamespace(metric=row["metric"], reference=row["reference"], choices=row.get("choices"), meta=row.get("meta", {})), text)) if not error else 0.0
                    result = {"dataset": dataset, "variant": variant, "model": model, "utt_id": row["utt_id"], "prediction": text, "error": error, "score": score, "latency_s": time.time() - started, "detector": row["detector"]}
                    pred_fp.write(json.dumps(result, ensure_ascii=False) + "\n"); pred_fp.flush()
                    pair_fp.write(json.dumps({**row, "model": model, "prediction": text, "error": error, "score": score}, ensure_ascii=False) + "\n"); pair_fp.flush()
                pred_fp.close(); pair_fp.close()
                latest_results: dict[str, dict[str, Any]] = {}
                for line in pred_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        item = json.loads(line)
                        latest_results[item["utt_id"]] = item
                all_results = list(latest_results.values())
                summary = {"dataset": dataset, "variant": variant, "model": model, "n": len(rows), "n_completed": len(all_results), "n_errors": sum(bool(x.get("error")) for x in all_results), "accuracy": sum(float(x.get("score", 0.0)) for x in all_results) / len(rows) if rows else 0.0, "scoring_version": "accuracy_format_aware_v2", "detector_report": str(args.detector)}
                (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("build", "eval", "all"), default="all")
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
    p.add_argument("--config", type=Path, default=ROOT / "model_infer/config.toml")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    p.add_argument("--models", nargs="+", default=["all"])
    p.add_argument("--variants", nargs="+", default=["all"], choices=["all", "our_second_noisy", "our_second_clean"])
    p.add_argument("--num-samples", type=int, default=0, help="0 means all available samples (100 per dataset).")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    models = list(MODELS) if "all" in args.models else args.models
    variants = ["our_second_noisy", "our_second_clean"] if "all" in args.variants else args.variants
    if args.phase in ("build", "all"):
        build_manifests(args.source, args.out, args.detector, args.datasets, args.num_samples, args.seed)
    if args.phase in ("eval", "all"):
        evaluate(args, models, variants, args.datasets)


if __name__ == "__main__":
    main()
