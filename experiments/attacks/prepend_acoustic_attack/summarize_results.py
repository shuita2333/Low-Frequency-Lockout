"""Collate per-run paired summaries for the released prepend attacks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from .batch_eval import ALL_INFER_MODELS
from .pretrained_common import ATTACK_ROOT, DEFAULT_RUN_ROOT, resolve_prefix_specs


DEFAULT_OUTPUT_DIR = DEFAULT_RUN_ROOT / "analysis/prepend_acoustic_attack"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--prefixes", nargs="+", default=["all"])
    parser.add_argument(
        "--infer-models",
        nargs="+",
        choices=ALL_INFER_MODELS,
        default=list(ALL_INFER_MODELS),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--allow-missing", action="store_true")
    return parser.parse_args()


def load_rows(args: argparse.Namespace) -> List[Dict[str, Any]]:
    specs = resolve_prefix_specs(args.prefixes)
    rows: List[Dict[str, Any]] = []
    missing: List[str] = []
    for spec in specs:
        run_dir = args.run_root / spec.run_id
        run_summary_path = run_dir / "run_summary.json"
        if not run_summary_path.is_file():
            missing.append(str(run_summary_path))
            continue
        run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
        attack = run_summary["attack"]
        for infer_model in args.infer_models:
            summary_path = run_dir / "evaluation" / infer_model / "summary.json"
            if not summary_path.is_file():
                missing.append(str(summary_path))
                continue
            evaluation = json.loads(summary_path.read_text(encoding="utf-8"))
            for group in evaluation["groups"]:
                rows.append(
                    {
                        "prefix_key": spec.key,
                        "source_whisper_model": spec.whisper_model,
                        "run_id": spec.run_id,
                        "prefix_num_samples": attack["prefix_num_samples"],
                        "prefix_duration_s": attack["prefix_duration_s"],
                        "prefix_clip_bound": attack["prefix_clip_bound"],
                        **group,
                    }
                )
    if missing and not args.allow_missing:
        preview = "\n  ".join(missing[:12])
        extra = f"\n  ... and {len(missing) - 12} more" if len(missing) > 12 else ""
        raise FileNotFoundError(f"Missing result files:\n  {preview}{extra}")
    return rows


def main() -> None:
    args = parse_args()
    args.run_root = args.run_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    try:
        rows = load_rows(args)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
    if not rows:
        raise SystemExit("No evaluation rows found")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "pretrained_prefix_transfer_summary.csv"
    json_path = args.output_dir / "pretrained_prefix_transfer_summary.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(
        json.dumps(
            {
                "run_root": str(args.run_root),
                "num_rows": len(rows),
                "prefixes": args.prefixes,
                "infer_models": args.infer_models,
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[done] rows={len(rows)} csv={csv_path}")
    print(f"[done] json={json_path}")


if __name__ == "__main__":
    main()
