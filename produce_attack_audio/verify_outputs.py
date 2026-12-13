from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path
from typing import Dict, List

import numpy as np


def read_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> List[Dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def wav_info(path: Path) -> Dict[str, int]:
    with wave.open(str(path), "rb") as wf:
        return {
            "sample_rate": wf.getframerate(),
            "num_samples": wf.getnframes(),
            "channels": wf.getnchannels(),
            "sample_width": wf.getsampwidth(),
        }


def verify_run(run_dir: Path, splits: List[str]) -> Dict[str, object]:
    summary = read_json(run_dir / "run_summary.json")
    template_summary = read_json(run_dir / "templates" / "template_summary.json")
    state_model = read_json(run_dir / "train_stats" / "state_model.json")
    template_wav = run_dir / "templates" / "global_template.wav"
    template_info = wav_info(template_wav)
    errors: List[str] = []
    warnings: List[str] = []

    if template_info["sample_rate"] != template_summary["sample_rate"]:
        errors.append("template sample-rate mismatch")
    if template_info["num_samples"] != template_summary["num_samples"]:
        errors.append("template sample-count mismatch")

    A = np.asarray(state_model["transition_matrix"], dtype=float)
    row_sums = A.sum(axis=1)
    for i, row_sum in enumerate(row_sums):
        if not (abs(row_sum - 1.0) < 1e-6 or abs(row_sum) < 1e-12):
            errors.append(f"transition matrix row {i} sums to {row_sum}")
    props = np.asarray(state_model["state_proportions"], dtype=float)
    if abs(float(props.sum()) - 1.0) > 1e-6:
        errors.append(f"state proportions sum to {props.sum()}")

    checked_files = 0
    for split in splits:
        split_dir = run_dir / "adv" / split
        if not split_dir.is_dir():
            errors.append(f"missing split output: {split_dir}")
            continue
        for dataset_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            manifest = dataset_dir / "metadata.jsonl"
            if not manifest.is_file():
                errors.append(f"missing manifest: {manifest}")
                continue
            rows = read_jsonl(manifest)
            wavs = sorted((dataset_dir / "audio").glob("*.wav"))
            if len(rows) != len(wavs):
                errors.append(f"{dataset_dir}: manifest rows {len(rows)} != wavs {len(wavs)}")
            for row in rows:
                out = dataset_dir / row["audio_path"]
                clean = Path(row["clean_audio_path"])
                if not out.is_file():
                    errors.append(f"missing adversarial wav: {out}")
                    continue
                if not clean.is_file():
                    errors.append(f"missing clean source: {clean}")
                    continue
                oi = wav_info(out)
                ci = wav_info(clean)
                if oi["sample_rate"] != ci["sample_rate"]:
                    errors.append(f"sample-rate mismatch for {out}")
                if oi["num_samples"] != ci["num_samples"]:
                    errors.append(f"sample-count mismatch for {out}")
                if oi["channels"] != 1 or oi["sample_width"] != 2:
                    errors.append(f"unexpected wav format for {out}: {oi}")
                for key in ["snr_db_measured_global", "clipped_fraction", "audio_stats_adversarial", "attack"]:
                    if key not in row:
                        errors.append(f"{out}: missing metadata field {key}")
                budget = row.get("attack_rms_budget")
                normalization = row.get("attack_rms_normalization", {})
                if budget is not None:
                    measured = float(normalization.get("rms_after", 0.0))
                    if abs(measured - float(budget)) > 1e-4:
                        errors.append(f"{out}: perturbation RMS {measured} != budget {budget}")
                checked_files += 1

    result = {
        "run_dir": str(run_dir),
        "splits": splits,
        "checked_files": checked_files,
        "template_info": template_info,
        "template_summary": template_summary,
        "transition_row_sums": row_sums.tolist(),
        "state_proportion_sum": float(props.sum()),
        "errors": errors,
        "warnings": warnings,
        "ok": not errors,
    }
    verification_dir = run_dir / "verification"
    verification_dir.mkdir(parents=True, exist_ok=True)
    (verification_dir / "verification_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Verify produce_attack_audio run outputs.")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=None, help="Accepted for CLI compatibility; not required.")
    p.add_argument("--splits", nargs="+", default=["test"])
    args = p.parse_args()
    result = verify_run(args.run_dir, args.splits)
    print(json.dumps({
        "ok": result["ok"],
        "checked_files": result["checked_files"],
        "errors": result["errors"],
        "warnings": result["warnings"],
        "transition_row_sums": result["transition_row_sums"],
        "state_proportion_sum": result["state_proportion_sum"],
    }, ensure_ascii=False, indent=2))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
