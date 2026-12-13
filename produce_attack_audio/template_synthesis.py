from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .audio_utils import audio_stats, write_int16_wav
from .config import TemplateConfig
from .frequency_utils import decode_most_likely_state_sequence, synthesize_lowfreq_waveform
from .data_io import write_json, write_jsonl


def generate_segment_sequences(segments_s: List[List[float]], state_model: Dict[str, object],
                               mean_corpus_duration_s: float) -> List[Dict[str, object]]:
    proportions = np.asarray(state_model["state_proportions"], dtype=np.float64)
    transition_matrix = np.asarray(state_model["transition_matrix"], dtype=np.float64)
    freq_states_hz = np.asarray(state_model["freq_states_hz"], dtype=np.float64)
    out: List[Dict[str, object]] = []
    for i, (start_s, end_s) in enumerate(segments_s):
        duration_s = max(0.0, float(end_s) - float(start_s))
        if duration_s <= 0:
            continue
        period_s = duration_s
        num_slots = max(1, int(round(period_s / mean_corpus_duration_s)) + 1)
        states = decode_most_likely_state_sequence(
            transition_matrix, num_slots, proportions
        )
        slot_duration_s = period_s / num_slots
        freqs = freq_states_hz[states.astype(np.int64)]
        out.append({
            "segment_index": i,
            "start_s": float(start_s),
            "end_s": float(end_s),
            "duration_s": duration_s,
            "slot_duration_s": slot_duration_s,
            "T_slot": int(num_slots),
            "state_sequence_objective": "Viterbi log-transition probability with adjacent states different",
            "actual_switches": int(np.sum(states[1:] != states[:-1])) if states.size > 1 else 0,
            "actual_switch_rate": float(np.mean(states[1:] != states[:-1])) if states.size > 1 else 0.0,
            "generated_duration_s": duration_s,
            "unused_tail_s": 0.0,
            "states": states.astype(int).tolist(),
            "frequencies_hz": freqs.astype(float).tolist(),
        })
    return out


def build_global_template(schedule_summary: Dict[str, object], state_model: Dict[str, object],
                          template_cfg: TemplateConfig,
                          out_dir: Path) -> Tuple[np.ndarray, Dict[str, object], List[Dict[str, object]]]:
    segments_s = schedule_summary["segments_s"]
    l_ctx_s = float(schedule_summary["L_ctx_s"])
    sample_rate = int(template_cfg.sample_rate)
    n = max(1, int(round(l_ctx_s * sample_rate)))
    template = np.zeros(n, dtype=np.float32)
    segment_infos = generate_segment_sequences(
        segments_s, state_model, float(schedule_summary["mean_corpus_duration_s"])
    )
    freq_states_hz = np.asarray(state_model["freq_states_hz"], dtype=np.float64)

    for info in segment_infos:
        states = np.asarray(info["states"], dtype=np.int16)
        wave = synthesize_lowfreq_waveform(
            states, freq_states_hz, float(info["duration_s"]), sample_rate,
            1.0, float(template_cfg.fade_ms))
        start = int(round(float(info["start_s"]) * sample_rate))
        end = min(n, start + wave.size)
        if end > start:
            template[start:end] += wave[:end - start]
        info["placed_start_sample"] = int(start)
        info["placed_end_sample"] = int(end)
        info["placed_samples"] = int(max(0, end - start))

    template = template.astype(np.float32, copy=False)
    nonzero = np.abs(template) > 1e-12
    measured_coverage = float(np.mean(nonzero)) if template.size else 0.0
    summary = {
        "L_ctx_s": l_ctx_s,
        "num_samples": int(template.size),
        "sample_rate": sample_rate,
        "L_on_s": schedule_summary["L_on_s"],
        "L_off_s": schedule_summary["L_off_s"],
        "period_s": schedule_summary["period_s"],
        "duty_cycle_target": schedule_summary["duty_cycle"],
        "duty_cycle_measured_nonzero": measured_coverage,
        "num_segments": len(segment_infos),
        "num_states": int(state_model["num_states"]),
        "rms_budget": float(template_cfg.rms_budget),
        "fade_ms": float(template_cfg.fade_ms),
        "audio_stats": audio_stats(template),
        "template_npy_is_unclipped": True,
        "template_wav_is_clipped_preview": True,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "global_template.npy", template)
    write_int16_wav(out_dir / "global_template.wav", template, sample_rate)
    write_json(out_dir / "template_summary.json", summary)
    write_jsonl(out_dir / "template_segments.jsonl", segment_infos)
    return template, summary, segment_infos
