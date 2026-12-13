"""Compare the PyTorch DFL port with the authors' imported TF1 meta graph."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch

from dfl import DFLConfig, load_dfl_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--length", type=int, default=2049)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.length <= 0:
        raise SystemExit("--length must be positive")
    tf.compat.v1.disable_eager_execution()
    checkpoint = args.checkpoint.expanduser().resolve()
    meta_path = Path(str(checkpoint) + ".meta")
    graph = tf.Graph()
    with graph.as_default():
        saver = tf.compat.v1.train.import_meta_graph(str(meta_path), clear_devices=True)
    input_tensor = graph.get_tensor_by_name("Placeholder:0")
    output_tensor = graph.get_tensor_by_name("se_fc_last/BiasAdd:0")

    generator = np.random.default_rng(args.seed)
    time_axis = np.arange(args.length, dtype=np.float32) / 16000.0
    waveform = (
        0.08 * np.sin(2.0 * np.pi * 223.0 * time_axis)
        + 0.03 * np.sin(2.0 * np.pi * 997.0 * time_axis)
        + generator.normal(0.0, 0.005, args.length)
    ).astype(np.float32)
    tf_input = waveform.reshape(1, 1, -1, 1)

    config = tf.compat.v1.ConfigProto(device_count={"GPU": 0})
    with tf.compat.v1.Session(graph=graph, config=config) as session:
        session.run(tf.compat.v1.global_variables_initializer())
        saver.restore(session, str(checkpoint))
        reference = session.run(output_tensor, feed_dict={input_tensor: tf_input})
    reference = np.asarray(reference, dtype=np.float32).reshape(-1)

    model, device = load_dfl_model(args.weights, device="cpu", config=DFLConfig())
    model_input = torch.from_numpy(waveform).view(1, 1, -1).to(device)
    with torch.inference_mode():
        candidate = model(model_input).cpu().numpy().reshape(-1)

    difference = np.abs(reference - candidate)
    report = {
        "length": args.length,
        "max_abs_error": float(np.max(difference)),
        "mean_abs_error": float(np.mean(difference)),
        "reference_peak": float(np.max(np.abs(reference))),
        "candidate_peak": float(np.max(np.abs(candidate))),
        "allclose": bool(
            np.allclose(reference, candidate, atol=args.atol, rtol=args.rtol)
        ),
        "atol": args.atol,
        "rtol": args.rtol,
    }
    print(json.dumps(report, indent=2))
    if not report["allclose"]:
        raise SystemExit("TensorFlow/PyTorch parity check failed")


if __name__ == "__main__":
    main()
