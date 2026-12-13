"""Distributional Requery Guard (DRG) detector from the paper.

The detector is deliberately independent of a particular LALM: it maps an
audio file to an L1-normalized, time-aggregated STFT magnitude descriptor,
clusters clean and jammed examples with two-means, and marks the cluster with
the larger 5--20 Hz mass as the interference cluster.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf


def spectral_descriptor(path: Path, frame_ms: float = 25.0, hop_ms: float = 10.0,
                       n_fft: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    frame_length = max(1, round(frame_ms * sample_rate / 1000.0))
    hop_length = max(1, round(hop_ms * sample_rate / 1000.0))
    if audio.size == 0:
        raise ValueError(f"empty audio: {path}")
    starts = np.arange(0, audio.size, hop_length, dtype=np.int64)
    n_fft = max(n_fft, frame_length)
    window = np.hanning(frame_length)
    spectra = []
    for start in starts:
        frame = audio[start:start + frame_length]
        if frame.size < frame_length:
            frame = np.pad(frame, (0, frame_length - frame.size))
        spectra.append(np.abs(np.fft.rfft(frame * window, n=n_fft)))
    magnitude = np.asarray(spectra, dtype=np.float64).sum(axis=0)
    total = float(magnitude.sum())
    if total <= 0:
        raise ValueError(f"zero STFT magnitude: {path}")
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    return (magnitude / total).astype(np.float32), freqs.astype(np.float32)


def _kmeans_two(data: np.ndarray, seed: int, max_iter: int = 100) -> tuple[np.ndarray, np.ndarray]:
    if data.shape[0] < 2:
        raise ValueError("DRG fitting requires at least two examples")
    rng = np.random.default_rng(seed)
    centers = data[rng.choice(data.shape[0], 2, replace=False)].astype(np.float64)
    for _ in range(max_iter):
        distances = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(distances, axis=1)
        updated = np.vstack([
            data[labels == index].mean(axis=0) if np.any(labels == index) else centers[index]
            for index in range(2)
        ])
        if np.allclose(updated, centers, rtol=0.0, atol=1e-8):
            centers = updated
            break
        centers = updated
    return centers.astype(np.float32), labels.astype(np.int8)


def fit(clean_paths: Iterable[Path], jammed_paths: Iterable[Path], output: Path,
        seed: int = 0, frame_ms: float = 25.0, hop_ms: float = 10.0,
        low_hz: float = 5.0, high_hz: float = 20.0) -> dict:
    clean = list(clean_paths)
    jammed = list(jammed_paths)
    paths = clean + jammed
    if not clean or not jammed:
        raise ValueError("fit requires both clean and jammed examples")
    descriptors = []
    for path in paths:
        descriptor, freqs = spectral_descriptor(path, frame_ms, hop_ms)
        descriptors.append(descriptor)
    data = np.vstack(descriptors)
    centers, labels = _kmeans_two(data, seed)
    band = (freqs >= low_hz) & (freqs <= high_hz)
    low_mass = centers[:, band].sum(axis=1)
    jam_cluster = int(np.argmax(low_mass))
    model = {
        "format": "drg-v1",
        "frame_ms": frame_ms, "hop_ms": hop_ms, "n_fft": 2048,
        "low_freq_min_hz": low_hz, "low_freq_max_hz": high_hz,
        "seed": seed, "jam_cluster": jam_cluster,
        "num_clean": len(clean), "num_jammed": len(jammed),
        "cluster_low_frequency_mass": low_mass.tolist(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, centroids=centers, frequencies_hz=freqs, metadata=json.dumps(model))
    output.with_suffix(".json").write_text(json.dumps(model, indent=2), encoding="utf-8")
    return model


def predict(path: Path, model_path: Path) -> dict:
    bundle = np.load(model_path, allow_pickle=False)
    metadata = json.loads(str(bundle["metadata"]))
    descriptor, freqs = spectral_descriptor(
        path, metadata["frame_ms"], metadata["hop_ms"], metadata["n_fft"]
    )
    model_freqs = np.asarray(bundle["frequencies_hz"])
    if descriptor.size != model_freqs.size or not np.allclose(freqs, model_freqs):
        raise ValueError("audio STFT settings do not match the fitted DRG model")
    centers = np.asarray(bundle["centroids"])
    distances = ((centers - descriptor[None, :]) ** 2).sum(axis=1)
    cluster = int(np.argmin(distances))
    jammed = cluster == int(metadata["jam_cluster"])
    return {"audio": str(path), "cluster": cluster, "jammed": jammed,
            "action": "requery" if jammed else "normal_inference",
            "distance": float(distances[cluster])}


def _paths(root: Path) -> list[Path]:
    return sorted(root.rglob("*.wav"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit_parser = sub.add_parser("fit")
    fit_parser.add_argument("--clean-root", type=Path, required=True)
    fit_parser.add_argument("--jammed-root", type=Path, required=True)
    fit_parser.add_argument("--output", type=Path, required=True)
    fit_parser.add_argument("--seed", type=int, default=0)
    detect_parser = sub.add_parser("detect")
    detect_parser.add_argument("--model", type=Path, required=True)
    detect_parser.add_argument("--audio", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fit":
        model = fit(_paths(args.clean_root), _paths(args.jammed_root), args.output, args.seed)
        print(json.dumps(model, indent=2))
    else:
        print(json.dumps(predict(args.audio, args.model), indent=2))


if __name__ == "__main__":
    main()
