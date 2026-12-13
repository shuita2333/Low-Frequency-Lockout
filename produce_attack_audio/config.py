from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = ROOT / "data"
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "ill_d070_rms400_numstates4"
DATASET_FOLDERS = [
    "librispeech",
    "ravdess",
    "CoVoST2_en_zh-CN",
    "mmau_speech",
    "mmau_sound",
    "mmau_music",
]


@dataclass
class AudioRecord:
    split: str
    folder_dataset: str
    loader_dataset: str
    utt_id: str
    audio_path: Path
    rel_audio_path: str
    sample_rate: int
    num_samples: int
    duration_s: float
    reference: str = ""
    prompt: str = ""
    task: str = ""
    metric: str = ""
    choices: Optional[List[str]] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ScheduleConfig:
    duty_cycle: float = 0.70
    duration_model_path: str = ""
    duration_device: str = "cuda:0"
    duration_local_files_only: bool = True
    duration_window_seconds: tuple[float, ...] = (1.0, 5.0, 10.0)


@dataclass
class FrequencyModelConfig:
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    threshold_mode: str = "adaptive"
    relative_threshold_db: float = -40.0
    noise_percentile: float = 10.0
    noise_margin_db: float = 6.0
    peak_margin_db: float = 3.0
    absolute_energy: float = 1e-6
    low_freq_min_hz: float = 5.0
    low_freq_max_hz: float = 20.0
    num_states: int = 4
    laplace_alpha: float = 1.0
    active_only: bool = False


@dataclass
class TemplateConfig:
    sample_rate: int = 16000
    rms_budget: float = 4.0
    fade_ms: float = 10.0


@dataclass
class MixConfig:
    template_offset_policy: str = "start"


@dataclass
class PipelineConfig:
    data_root: Path = DEFAULT_DATA_ROOT
    train_split: str = "train"
    target_splits: List[str] = field(default_factory=lambda: ["test"])
    datasets: List[str] = field(default_factory=lambda: list(DATASET_FOLDERS))
    output_dir: Path = DEFAULT_OUTPUT_DIR
    seed: int = 0
    overwrite: bool = False
    max_files_per_dataset: Optional[int] = None
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    frequency: FrequencyModelConfig = field(default_factory=FrequencyModelConfig)
    template: TemplateConfig = field(default_factory=TemplateConfig)
    mix: MixConfig = field(default_factory=MixConfig)

    def to_jsonable(self) -> Dict[str, Any]:
        obj = asdict(self)
        obj["data_root"] = str(self.data_root)
        obj["output_dir"] = str(self.output_dir)
        return obj
