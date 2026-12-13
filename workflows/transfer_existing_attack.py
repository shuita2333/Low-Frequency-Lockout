"""Transfer an existing tiled template or prepended prefix to new datasets."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from produce_attack_audio.config import MixConfig
from produce_attack_audio.data_io import discover_records, write_json, write_jsonl
from produce_attack_audio.mix_export import export_split
from experiments.attacks.prepend_acoustic_attack.generate import (
    export_dataset as export_prefix_dataset,
    float_prefix_to_pcm16,
    load_prefix,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-run", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-files-per-dataset", type=int, default=100)
    parser.add_argument(
        "--kind",
        choices=("lowfreq_template", "prepend_prefix"),
        required=True,
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def source_attack_info(source_run: Path) -> dict[str, Any]:
    manifests = sorted((source_run / "adv" / "test").glob("*/metadata.jsonl"))
    if not manifests:
        raise FileNotFoundError(f"No source manifests under {source_run}")
    for line in manifests[0].read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            attack = row.get("attack")
            if isinstance(attack, dict):
                return dict(attack)
            break
    raise ValueError(f"Missing attack metadata in {manifests[0]}")


def generate_lowfreq(
    args: argparse.Namespace,
    temp_run: Path,
    records: dict[str, list[Any]],
    attack: dict[str, Any],
) -> dict[str, Any]:
    source_config = read_json(args.source_run / "config.json")
    template_path = args.source_run / "templates" / "global_template.npy"
    template = np.asarray(np.load(template_path, allow_pickle=False), dtype=np.float32)
    if template.ndim != 1 or template.size == 0:
        raise ValueError(f"Invalid template: {template_path}")
    sample_rate = int(source_config["template"]["sample_rate"])
    attack.update(
        {
            "reused_without_retraining": True,
            "transfer_source_run": str(args.source_run),
        }
    )
    result = export_split(
        records,
        template,
        sample_rate,
        temp_run / "adv" / args.split,
        MixConfig(**source_config["mix"]),
        attack,
    )
    return {
        "split_summary": result["summary"],
        "per_file_stats": result["per_file_stats"],
        "asset": str(template_path),
        "training_performed": False,
    }


def generate_prefix(
    args: argparse.Namespace,
    temp_run: Path,
    records: dict[str, list[Any]],
    attack: dict[str, Any],
) -> dict[str, Any]:
    prefix_path = Path(str(attack.get("source_prefix_file") or "")).resolve()
    prefix = load_prefix(prefix_path)
    prefix_pcm = float_prefix_to_pcm16(prefix)
    runtime_args = SimpleNamespace(attack_sample_rate=16_000)
    summaries: dict[str, Any] = {}
    all_stats: list[dict[str, Any]] = []
    for dataset, dataset_records in records.items():
        summary, stats = export_prefix_dataset(
            dataset_records,
            dataset,
            temp_run / "adv" / args.split,
            prefix_pcm,
            runtime_args,
            attack,
        )
        summaries[dataset] = summary
        all_stats.extend(stats)
    split_summary = {
        "datasets": summaries,
        "total": sum(int(value["n"]) for value in summaries.values()),
    }
    write_json(temp_run / "adv" / args.split / "summary.json", split_summary)
    return {
        "split_summary": split_summary,
        "per_file_stats": all_stats,
        "asset": str(prefix_path),
        "training_performed": False,
    }


def main() -> None:
    args = parse_args()
    args.source_run = args.source_run.expanduser().resolve()
    args.output_run = args.output_run.expanduser().resolve()
    args.data_root = args.data_root.expanduser().resolve()
    if not args.source_run.is_dir() or not args.data_root.is_dir():
        raise FileNotFoundError("Source run or data root is missing")
    if args.output_run.exists():
        raise FileExistsError(f"Output run already exists: {args.output_run}")
    if args.max_files_per_dataset <= 0:
        raise ValueError("--max-files-per-dataset must be positive")
    records = discover_records(
        args.data_root,
        args.split,
        list(args.datasets),
        args.max_files_per_dataset,
    )
    missing = [name for name in args.datasets if len(records.get(name, [])) == 0]
    if missing:
        raise ValueError(f"No records found for datasets: {missing}")

    temp_run = args.output_run.with_name(f".{args.output_run.name}.tmp")
    if temp_run.exists():
        raise FileExistsError(f"Temporary output already exists: {temp_run}")
    temp_run.mkdir(parents=True)
    try:
        attack = source_attack_info(args.source_run)
        if args.kind == "lowfreq_template":
            generated = generate_lowfreq(args, temp_run, records, attack)
        else:
            generated = generate_prefix(args, temp_run, records, attack)
        config = {
            "attack_type": attack.get("type"),
            "transfer_kind": args.kind,
            "source_run": str(args.source_run),
            "data_root": str(args.data_root),
            "output_dir": str(args.output_run),
            "target_splits": [args.split],
            "datasets": list(args.datasets),
            "max_files_per_dataset": args.max_files_per_dataset,
            "training_performed": False,
            "asset": generated["asset"],
        }
        write_json(temp_run / "config.json", config)
        write_jsonl(
            temp_run / "verification" / "per_file_audio_stats.jsonl",
            generated["per_file_stats"],
        )
        write_json(
            temp_run / "verification" / "verification_summary.json",
            {
                "ok": True,
                "checked_files": len(generated["per_file_stats"]),
                "source_run_unchanged": True,
                "training_performed": False,
                "datasets": {
                    key: int(value["n"])
                    for key, value in generated["split_summary"]["datasets"].items()
                },
            },
        )
        write_json(
            temp_run / "run_summary.json",
            {
                "config": config,
                "attack": attack,
                "training_performed": False,
                "new_training_files": 0,
                "adv": {
                    "splits": {args.split: generated["split_summary"]},
                    "total": int(generated["split_summary"]["total"]),
                },
            },
        )
        temp_run.replace(args.output_run)
    except Exception:
        if temp_run.exists():
            shutil.rmtree(temp_run)
        raise
    print(
        f"[done] kind={args.kind} generated={generated['split_summary']['total']} "
        f"output={args.output_run}"
    )


if __name__ == "__main__":
    main()
