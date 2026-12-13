"""Convert the authors' TensorFlow DFL checkpoint to a safe NumPy archive.

TensorFlow is needed only for this one-time conversion.  Runtime inference in
``dfl.py`` depends on PyTorch, SciPy, and NumPy but not TensorFlow.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf


OFFICIAL_COMMIT = "32bfcba7a153ef217fda0290ccda0e68742ea353"
OFFICIAL_REPOSITORY = (
    "https://github.com/francoisgermain/"
    "SpeechDenoisingWithDeepFeatureLosses"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Prefix of se_model.ckpt, without .index/.meta suffix",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata-output", type=Path, required=True)
    return parser.parse_args()


def tensor(reader: Any, name: str) -> np.ndarray:
    try:
        return np.asarray(reader.get_tensor(name), dtype=np.float32)
    except Exception as exc:
        raise ValueError(f"Missing or unreadable checkpoint tensor: {name}") from exc


def convert_block(reader: Any, source: str, target: str) -> dict[str, np.ndarray]:
    weights = tensor(reader, f"{source}/weights")
    if weights.ndim != 4 or weights.shape[0] != 1:
        raise ValueError(f"Unexpected convolution shape for {source}: {weights.shape}")
    return {
        f"{target}_weight": np.transpose(weights, (3, 2, 0, 1)),
        f"{target}_w0": tensor(reader, f"{source}/w0"),
        f"{target}_w1": tensor(reader, f"{source}/w1"),
        f"{target}_beta": tensor(reader, f"{source}/BatchNorm/beta"),
    }


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    checkpoint_files = [
        Path(str(checkpoint) + ".index"),
        Path(str(checkpoint) + ".meta"),
        Path(str(checkpoint) + ".data-00000-of-00001"),
    ]
    missing = [str(path) for path in checkpoint_files if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing checkpoint files: {missing}")

    reader = tf.train.load_checkpoint(str(checkpoint))
    arrays: dict[str, np.ndarray] = {}
    for index in range(13):
        arrays.update(convert_block(reader, f"se_conv_{index}", f"se_conv_{index}"))
    arrays.update(convert_block(reader, "se_conv_last", "se_conv_last"))

    output_weights = tensor(reader, "se_fc_last/weights")
    if output_weights.shape != (1, 1, 64, 1):
        raise ValueError(f"Unexpected output convolution shape: {output_weights.shape}")
    arrays["se_fc_last_weight"] = np.transpose(output_weights, (3, 2, 0, 1))
    arrays["se_fc_last_bias"] = tensor(reader, "se_fc_last/biases")

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(output)

    metadata: dict[str, Any] = {
        "format": "numpy_npz_no_pickle",
        "method": "Speech Denoising with Deep Feature Losses",
        "repository": OFFICIAL_REPOSITORY,
        "official_commit": OFFICIAL_COMMIT,
        "official_checkpoint": "models/se_model.ckpt",
        "official_checkpoint_files_sha256": {
            path.name: sha256_file(path) for path in checkpoint_files
        },
        "converted_weights": output.name,
        "converted_weights_sha256": sha256_file(output),
        "architecture": {
            "sample_rate": 16000,
            "internal_layers": 13,
            "channels": 64,
            "kernel_size": 3,
            "dilations": [1] + [2**index for index in range(1, 13)],
            "final_kernel_size": 3,
            "adaptive_batch_norm_epsilon": 0.001,
            "leaky_relu_slope": 0.2,
        },
        "arrays": {
            name: list(value.shape) for name, value in sorted(arrays.items())
        },
    }
    metadata_output = args.metadata_output.expanduser().resolve()
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_temporary = metadata_output.with_suffix(metadata_output.suffix + ".tmp")
    metadata_temporary.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    metadata_temporary.replace(metadata_output)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
