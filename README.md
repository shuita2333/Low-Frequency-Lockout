# From Inaudible Inputs to Model Failures: Low-Frequency Safety Risks in LALMs

[Installation](#installation) · [Data layout](#data-layout) · [ILL](#generate-audio-with-ill) · [DRG](#detect-interference-with-drg) · [Other defenses](#other-defenses)

Can a signal that people barely hear change how a large audio-language model (LALM) interprets a recording? This repository accompanies our study of that question across six LALMs.

[![Paper overview showing the human–model perception gap, ILL waveform construction, DRG detection and requery, and evaluation results](assets/overview.png)](assets/overview.png)

*Figure 1. The top row shows how ILL constructs a reusable waveform. The bottom row shows how DRG decides whether to request a new recording. Click the figure to enlarge it.*

## Findings

- **Intermittent Low-Frequency Lockout (ILL)** uses attention patterns to estimate how long each active interval should last and spectral variation to select a sequence of low frequencies. In the paper, accuracy dropped by up to **67 percentage points**. Mean human audibility ratings were 1.33 for perturbed audio and 1.17 for clean audio.
- **Distributional Requery Guard (DRG)** detects shifts in the low-frequency spectrum and flags recordings for reacquisition. With a clean second recording, mean accuracy on attacked examples rose from **28.5% to 46.1%**.

## Release contents

This source release covers audio generation, verification, transfer, and defenses. Datasets, checkpoints, generated audio, predictions, and the full model evaluation pipeline are excluded.

| Path | Purpose |
| --- | --- |
| [produce_attack_audio/](produce_attack_audio/) | ILL generator and output verifier |
| [experiments/attacks/](experiments/attacks/) | Baseline methods and adapters |
| [experiments/defenses/](experiments/defenses/) | DRG, paired-input recovery, and signal processing defenses |
| [workflows/](workflows/) | Transfer an existing waveform to other datasets |
| [scripts/](scripts/) | Bash launchers for generation and defense |

## Installation

Use Python 3.9 or newer. The commands below assume Bash and a checkout of this repository.

```bash
git clone https://github.com/shuita2333/Low-Frequency-Lockout.git
cd Low-Frequency-Lockout
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The base installation is sufficient for the DRG detector. For ILL, install the model dependencies and obtain a local copy of Qwen2.5-Omni-7B for duration estimation.

```bash
python -m pip install -e ".[models]"
```

See [third-party notices](THIRD_PARTY.md) for external projects, licenses, and checkpoints.

## Data layout

The core generator expects the following layout. `metadata.jsonl` is optional;
when it is absent, WAV files are discovered from the `audio/` directory.

```text
data/
  train/
    <dataset>/
      audio/*.wav
      metadata.jsonl
  test/
    <dataset>/
      audio/*.wav
      metadata.jsonl
```

## Generate audio with ILL

Replace the model path below with your local checkpoint directory. This small run processes up to two files per dataset. Use a fresh output directory for each run.

```bash
python -m produce_attack_audio.cli \
  --data-root data \
  --datasets all \
  --max-files-per-dataset 2 \
  --output-dir runs/smoke \
  --duration-model-path /path/to/Qwen2.5-Omni-7B \
  --duration-window-seconds 1 5 10 \
  --duty-cycle 0.70 \
  --num-states 4 \
  --laplace-alpha 1.0 \
  --rms-budget 4.0
```

The generator estimates `L_on` from Qwen2.5-Omni's internal audio-token
self-attention. It averages attention across heads and layers, applies the
paper's scale-dependent boundary smoothing at 1/5/10-second scales, and sets
`L_on` to the corpus median of all detected intervals. The low-frequency
sequence is decoded by dynamic programming from a Laplace-smoothed transition
matrix, with adjacent states constrained to differ. Every complete perturbation
is centered and normalized to the common RMS budget (4.0 by default) before
mixing.

Verify the generated audio and metadata:

```bash
python -m produce_attack_audio.verify_outputs \
  --run-dir runs/smoke \
  --splits test
```

For an editable launcher, use `scripts/generate_adv.sh`. Alternative attack
methods are implemented under `experiments/attacks/`.

## Detect interference with DRG

Fit the [DRG detector](experiments/defenses/our_def/drg_detector.py) on two directories of WAV files, then check a held-out recording. Use the same sample rate for fitting and detection. Replace the example paths with your own.

```bash
python experiments/defenses/our_def/drg_detector.py fit \
  --clean-root data/clean \
  --jammed-root data/jammed \
  --output runs/drg_model.npz

python experiments/defenses/our_def/drg_detector.py detect \
  --model runs/drg_model.npz \
  --audio data/held_out.wav
```

The JSON response includes an `action` field. A value of `requery` means the application should request a second recording. With `normal_inference`, it can use the original recording. The detector itself only reports the decision.

## Other defenses

The [defense launcher](scripts/apply_defense.sh) accepts a method, source directory, output directory, and method-specific options. These examples use the ILL run above. DFL also requires a separately obtained checkpoint.

```bash
bash scripts/apply_defense.sh lf_suppression runs/smoke runs/filtered \
  --cutoff-hz 20 --datasets all

bash scripts/apply_defense.sh mmse_stsa runs/smoke runs/enhanced \
  --datasets all

bash scripts/apply_defense.sh dfl runs/smoke runs/denoised \
  --weights checkpoints/dfl_senet_official.npz --device cuda:0
```

For paired-input experiments, point the launcher at the generated `adv/test` directory and select datasets present in your run.

```bash
bash scripts/apply_defense.sh our_def runs/smoke/adv/test runs/paired \
  --phase build --datasets mmau_speech ravdess
```

Keep generated files under `runs/`, which Git ignores.
