"""S1 metric: fraction of pure perturbation energy in 20 Hz--8 kHz.

The table is intentionally not SNR.  It measures how much of the perturbation
itself lies in the human-audible band; 0% means no measurable audible-band
perturbation.  For prepend attacks the prefix is treated as the pure noise
segment, so no clean/attack waveform alignment is assumed.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import wave

import numpy as np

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


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, n, ch, width = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported PCM width: {path}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def audible_energy_fraction(noise: np.ndarray, sr: int) -> tuple[float, float]:
    """Return (energy %, RMS %) in the inclusive 20 Hz--8 kHz band."""
    x = np.asarray(noise, dtype=np.float64).reshape(-1)
    if not len(x):
        return 0.0, 0.0
    spectrum = np.fft.rfft(x)
    freq = np.fft.rfftfreq(len(x), d=1.0 / sr)
    total = float(np.sum(np.abs(spectrum) ** 2))
    band = (freq >= 20.0) & (freq <= min(8000.0, sr / 2.0))
    audible = float(np.sum(np.abs(spectrum[band]) ** 2))
    energy_pct = 100.0 * audible / max(total, 1e-30)
    return energy_pct, float(np.sqrt(max(energy_pct, 0.0) / 100.0) * 100.0)


def rows_for(dataset: str, attack: str) -> list[dict]:
    run = (MUSIC_RUNS if dataset == "mmau_music" else RUNS)[attack]
    path = ROOT / "runs" / run / "adv/test" / dataset / "metadata.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def perturbation_for(dataset: str, attack: str, row: dict) -> tuple[np.ndarray, int]:
    attack_meta = row.get("attack", {})
    clean_path = Path(row["clean_audio_path"])
    clean, sr = read_wav(clean_path)
    run = (MUSIC_RUNS if dataset == "mmau_music" else RUNS)[attack]
    adv_path = ROOT / "runs" / run / "adv/test" / dataset / row["audio_path"]

    if attack in {"Our", "Gaussian", "PNL-Nature", "PNL-Machine", "PNL-Human"}:
        # The original Our run stores template_path directly.  The aligned
        # Gaussian/PNL controls store their generated template inside the
        # current run and only expose its hash in each row.
        template_value = attack_meta.get("template_path")
        if template_value is None:
            template_value = str(ROOT / "runs" / run / "templates/global_template.npy")
        template_path = Path(template_value)
        template = np.asarray(np.load(template_path), dtype=np.float64).reshape(-1)
        offset = int(row.get("attack_template_offset_samples", 0))
        noise = np.resize(np.roll(template, offset), len(clean))
        scale = attack_meta.get("attack_per_record_scale_factor")
        if scale is not None:
            noise = noise * float(scale)
        return noise, sr
    if attack == "Audio-Adv.":
        adv, sr_adv = read_wav(adv_path)
        if sr_adv != sr:
            raise ValueError(f"Sample-rate mismatch: {adv_path}")
        n = min(len(clean), len(adv))
        return adv[:n] - clean[:n], sr
    if attack == "Whisper":
        prefix_path = Path(attack_meta["source_prefix_file"])
        return np.asarray(np.load(prefix_path), dtype=np.float64).reshape(-1), sr
    raise KeyError(attack)


def main() -> None:
    out = ROOT / "runs/s1_audible_noise_table"
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for dataset in DATASETS:
        for attack in ATTACKS:
            rows = rows_for(dataset, attack)
            energy, rms = [], []
            for row in rows:
                noise, sr = perturbation_for(dataset, attack, row)
                e, r = audible_energy_fraction(noise, sr)
                energy.append(e)
                rms.append(r)
            records.append({
                "dataset": dataset,
                "attack": attack,
                "audible_noise_energy_pct": float(np.mean(energy)),
                "audible_noise_rms_pct": float(np.mean(rms)),
                "n": len(rows),
            })
    with (out / "audible_noise_summary.json").open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    with (out / "audible_noise_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "attack", "audible_noise_energy_pct", "audible_noise_rms_pct", "n"])
        writer.writeheader()
        writer.writerows(records)
    lines = [
        "| Dataset | Clean | Our | Gaussian | PNL-Nature | PNL-Machine | "
        "PNL-Human | Audio-Adv. | Whisper |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        values = ["0.00%"]
        for attack in ATTACKS:
            if attack == "Our":
                pass
            rec = next(x for x in records if x["dataset"] == dataset and x["attack"] == attack)
            values.append(f"{rec['audible_noise_energy_pct']:.2f}%")
        lines.append("| " + dataset + " | " + " | ".join(values) + " |")
    lines += [
        "",
        "Metric: fraction of pure-perturbation energy in the 20 Hz--8 kHz band. "
        "Clean has no perturbation and is reported as 0%; lower values indicate "
        "better concealment.",
        "The CSV and JSON files in the same directory also store "
        "audible_noise_rms_pct as an auxiliary RMS-based metric.",
    ]
    (out / "audible_noise_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
