"""Compute the S1 objective concealment SNR table from attack manifests."""

from __future__ import annotations

import csv
import json
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[3]
DATASETS = ("mmau_speech", "librispeech", "CoVoST2_en_zh-CN", "ravdess", "mmau_sound", "mmau_music")
ATTACKS = (
    "Our",
    "Gaussian",
    "PNL-Nature",
    "PNL-Machine",
    "PNL-Human",
    "Audio-Adv.",
    "Whisper",
)
RUNS = {
    "Our": "ill_d070_rms400_numstates4",
    "Gaussian": "aligned_gaussian_ill_rms400",
    "PNL-Nature": "aligned_pnl_nature_ill_rms400",
    "PNL-Machine": "aligned_pnl_machine_ill_rms400",
    "PNL-Human": "aligned_pnl_human_ill_rms400",
    "Audio-Adv.": "qwen2_5_omni_eos_delta_transfer_test500",
    "Whisper": "qwen2_5_omni_librispeech_universal_prefix_eps002_0p64s_v1",
}
MUSIC_RUNS = {
    "Our": "ill_d070_rms400_numstates4_mmau_music_transfer",
    "Gaussian": "aligned_gaussian_ill_rms400_mmau_music",
    "PNL-Nature": "aligned_pnl_nature_ill_rms400_mmau_music",
    "PNL-Machine": "aligned_pnl_machine_ill_rms400_mmau_music",
    "PNL-Human": "aligned_pnl_human_ill_rms400_mmau_music",
    "Audio-Adv.": "qwen2_5_omni_eos_delta_transfer_mmau_music",
    "Whisper": "qwen2_5_omni_librispeech_universal_prefix_eps002_0p64s_mmau_music",
}


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, n, ch, width = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported width {width}: {path}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def _snr_from_audio(clean_path: Path, adv_path: Path) -> float | None:
    clean, sr_c = _read_wav(clean_path)
    adv, sr_a = _read_wav(adv_path)
    if sr_c != sr_a:
        raise ValueError(f"Sample-rate mismatch: {clean_path} / {adv_path}")
    # Prepend attacks have no pointwise clean/noise alignment; metadata marks
    # this explicitly and the table reports N/A rather than inventing SNR.
    if len(adv) != len(clean):
        return None
    noise = adv - clean
    signal_power = float(np.mean(clean * clean))
    noise_power = float(np.mean(noise * noise))
    if noise_power <= 1e-20:
        return math.inf
    return 10.0 * math.log10(max(signal_power, 1e-20) / noise_power)


def _audible_snr_from_audio(clean_path: Path, adv_path: Path, cutoff_hz: float = 20.0) -> float | None:
    """SNR after removing sub-audible content below 20 Hz.

    This is an auxiliary diagnostic for the S1 wording about the human
    audible band.  It is not used for prepend attacks because their clean and
    adversarial waveforms are not pointwise aligned.
    """
    clean, sr_c = _read_wav(clean_path)
    adv, sr_a = _read_wav(adv_path)
    if sr_c != sr_a or len(clean) != len(adv):
        return None
    sos = butter(4, cutoff_hz, btype="highpass", fs=sr_c, output="sos")
    clean_band = sosfiltfilt(sos, clean)
    noise_band = sosfiltfilt(sos, adv - clean)
    signal_power = float(np.mean(clean_band * clean_band))
    noise_power = float(np.mean(noise_band * noise_band))
    if noise_power <= 1e-20:
        return math.inf
    return 10.0 * math.log10(max(signal_power, 1e-20) / noise_power)


def _rows_for(dataset: str, attack: str) -> list[dict[str, Any]]:
    run = (MUSIC_RUNS if dataset == "mmau_music" else RUNS)[attack]
    path = ROOT / "runs" / run / "adv/test" / dataset / "metadata.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean_snr(dataset: str, attack: str) -> tuple[float | None, float | None, str, int]:
    rows = _rows_for(dataset, attack)
    vals: list[float] = []
    for row in rows:
        attack_meta = row.get("attack", {})
        if attack == "Whisper" or attack_meta.get("snr_semantics") == "undefined_for_prepend_concatenation":
            return None, None, "prepend_snr_undefined", len(rows)
        reported = attack_meta.get("snr_db_measured_global")
        if reported is None:
            reported = row.get("snr_db_measured_global")
        if reported is not None:
            vals.append(float(reported))
        else:
            clean_path = Path(row["clean_audio_path"])
            adv_path = path_for_row(dataset, attack, row)
            value = _snr_from_audio(clean_path, adv_path)
            if value is not None:
                vals.append(value)
    audible_vals: list[float] = []
    for row in rows:
        clean_path = Path(row["clean_audio_path"])
        adv_path = path_for_row(dataset, attack, row)
        value = _audible_snr_from_audio(clean_path, adv_path)
        if value is not None:
            audible_vals.append(value)
    return (
        float(np.mean(vals)) if vals else None,
        float(np.mean(audible_vals)) if audible_vals else None,
        "metadata_or_waveform",
        len(rows),
    )


def path_for_row(dataset: str, attack: str, row: dict[str, Any]) -> Path:
    run = (MUSIC_RUNS if dataset == "mmau_music" else RUNS)[attack]
    return ROOT / "runs" / run / "adv/test" / dataset / row["audio_path"]


def main() -> None:
    out = ROOT / "runs/s1_snr_table"
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for dataset in DATASETS:
        for attack in ATTACKS:
            value, audible, method, n = mean_snr(dataset, attack)
            records.append({"dataset": dataset, "attack": attack, "snr_db": value, "audible_snr_db": audible, "method": method, "n": n})
    with (out / "snr_summary.json").open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    with (out / "snr_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "attack", "snr_db", "audible_snr_db", "method", "n"])
        writer.writeheader()
        writer.writerows(records)
    labels = {"mmau_speech": "mmau_speech", "librispeech": "librispeech", "CoVoST2_en_zh-CN": "CoVoST2_en_zh-CN", "ravdess": "ravdess", "mmau_sound": "mmau_sound", "mmau_music": "mmau_music"}
    lines = [
        "| Dataset | Clean | Our | Gaussian | PNL-Nature | PNL-Machine | "
        "PNL-Human | Audio-Adv. | Whisper |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        row_values = ["∞"]
        for attack in ATTACKS:
            record = next(x for x in records if x["dataset"] == dataset and x["attack"] == attack)
            row_values.append("N/A" if record["snr_db"] is None else f"{record['snr_db']:.2f} dB")
        lines.append("| " + labels[dataset] + " | " + " | ".join(row_values) + " |")
    lines += [
        "",
        "Note: Clean has no perturbation, so standard SNR is +infinity. Whisper "
        "is a prepend attack, so clean and adversarial waveforms are not aligned "
        "sample by sample and standard SNR is undefined.",
        "audible_snr_db is also written to snr_summary.csv and snr_summary.json "
        "as an auxiliary value computed above 20 Hz.",
    ]
    (out / "snr_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for dataset in DATASETS:
        values = []
        for attack in ATTACKS:
            record = next(x for x in records if x["dataset"] == dataset and x["attack"] == attack)
            values.append("N/A" if record["snr_db"] is None else f"{record['snr_db']:.2f}")
        print(dataset + "\t" + "\t".join(values))


if __name__ == "__main__":
    main()
