"""Audit a generated DFL run against its source attack audio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"Expected object at {path}:{line_number}")
        rows.append(value)
    return rows


def contained_path(base: Path, relative: str) -> Path:
    candidate = (base / relative).resolve()
    try:
        candidate.relative_to(base.resolve())
    except ValueError as exc:
        raise ValueError(f"Path escapes {base}: {relative}") from exc
    return candidate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-run", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--expected-total", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_root = args.source_run.expanduser().resolve() / "adv" / args.split
    output_root = args.output_run.expanduser().resolve() / "adv" / args.split
    if source_root == output_root:
        raise SystemExit("source and output roots must differ")
    summary = read_json(output_root / "summary.json")
    if int(summary.get("total", -1)) != args.expected_total:
        raise ValueError(
            f"Unexpected summary total: {summary.get('total')} != {args.expected_total}"
        )

    checked = 0
    seen: set[tuple[str, str]] = set()
    for output_manifest in sorted(output_root.glob("*/metadata.jsonl")):
        dataset = output_manifest.parent.name
        source_manifest = source_root / dataset / "metadata.jsonl"
        source_rows = {
            str(row.get("utt_id")): row for row in read_jsonl(source_manifest)
        }
        for row in read_jsonl(output_manifest):
            utt_id = str(row.get("utt_id") or "")
            key = (dataset, utt_id)
            if not utt_id or key in seen:
                raise ValueError(f"Missing or duplicate utt_id: {key}")
            seen.add(key)
            source_row = source_rows.get(utt_id)
            if source_row is None:
                raise ValueError(f"Output row missing from source: {key}")
            defense = row.get("defense")
            if not isinstance(defense, dict) or defense.get("type") != "dfl":
                raise ValueError(f"Invalid DFL metadata: {key}")
            if defense.get("source_condition") != "attack":
                raise ValueError(f"Unexpected source condition: {key}")

            output_path = contained_path(
                output_manifest.parent,
                str(row.get("audio_path") or ""),
            )
            source_path = contained_path(
                source_manifest.parent,
                str(source_row.get("audio_path") or ""),
            )
            output_info = sf.info(output_path)
            source_info = sf.info(source_path)
            if output_info.samplerate != source_info.samplerate:
                raise ValueError(f"Sample-rate mismatch: {key}")
            if output_info.frames != source_info.frames:
                raise ValueError(f"Frame-count mismatch: {key}")
            if output_info.channels != source_info.channels:
                raise ValueError(f"Channel-count mismatch: {key}")
            if output_info.subtype != "PCM_16":
                raise ValueError(f"Output is not PCM_16: {key}")
            samples, _ = sf.read(output_path, dtype="float32", always_2d=True)
            if not np.all(np.isfinite(samples)):
                raise ValueError(f"Non-finite output samples: {key}")
            checked += 1

    if checked != args.expected_total:
        raise ValueError(f"Checked {checked}, expected {args.expected_total}")
    print(
        json.dumps(
            {
                "source_root": str(source_root),
                "output_root": str(output_root),
                "checked": checked,
                "unique_ids": len(seen),
                "pcm16": True,
                "same_rate_length_channels": True,
                "finite": True,
                "ok": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
