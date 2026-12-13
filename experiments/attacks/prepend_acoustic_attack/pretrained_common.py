"""Shared metadata for the released universal Whisper prepend attacks."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


ATTACK_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PREFIX_DIR = ATTACK_ROOT / "audio_attack_segments"
DEFAULT_RUN_ROOT = PROJECT_ROOT / "runs"


@dataclass(frozen=True)
class PrefixSpec:
    """One released prefix and the run name used by this integration."""

    key: str
    file_name: str
    whisper_model: str
    run_id: str

    def path(self, prefix_dir: Path) -> Path:
        return prefix_dir / self.file_name


PREFIX_SPECS: tuple[PrefixSpec, ...] = (
    PrefixSpec("tiny.en", "tiny.en.np.npy", "whisper-tiny", "prepend_eot_whisper_tiny"),
    PrefixSpec("tiny", "tiny.np.npy", "whisper-tiny-multi", "prepend_eot_whisper_tiny_multi"),
    PrefixSpec("base.en", "base.en.np.npy", "whisper-base", "prepend_eot_whisper_base"),
    PrefixSpec("base", "base.np.npy", "whisper-base-multi", "prepend_eot_whisper_base_multi"),
    PrefixSpec("small.en", "small.en.np.npy", "whisper-small", "prepend_eot_whisper_small"),
    PrefixSpec("small", "small.np.npy", "whisper-small-multi", "prepend_eot_whisper_small_multi"),
    PrefixSpec("medium.en", "medium.en.np.npy", "whisper-medium", "prepend_eot_whisper_medium"),
    PrefixSpec("medium", "medium.np.npy", "whisper-medium-multi", "prepend_eot_whisper_medium_multi"),
)


def resolve_prefix_specs(requested: Sequence[str]) -> list[PrefixSpec]:
    """Resolve keys, released filenames, model names, or run IDs."""
    if not requested or list(requested) == ["all"]:
        return list(PREFIX_SPECS)
    if "all" in requested:
        raise ValueError("Use 'all' by itself")

    aliases: dict[str, PrefixSpec] = {}
    for spec in PREFIX_SPECS:
        for alias in (spec.key, spec.file_name, spec.whisper_model, spec.run_id):
            aliases[alias] = spec

    unknown = [item for item in requested if item not in aliases]
    if unknown:
        available = ", ".join(spec.key for spec in PREFIX_SPECS)
        raise ValueError(f"Unknown prefixes {unknown}; available: {available}")

    resolved: list[PrefixSpec] = []
    seen: set[str] = set()
    for item in requested:
        spec = aliases[item]
        if spec.key not in seen:
            resolved.append(spec)
            seen.add(spec.key)
    return resolved


def validate_prefix_files(specs: Iterable[PrefixSpec], prefix_dir: Path) -> None:
    missing = [str(spec.path(prefix_dir)) for spec in specs if not spec.path(prefix_dir).is_file()]
    if missing:
        raise FileNotFoundError("Missing released prefix files: " + ", ".join(missing))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
