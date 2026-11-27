# CoDAL: Cross-Modal Active Learning with Conditional Coverage

<p align="center">
  <b>Implementation of CoDAL for active learning with vision-language models</b>
</p>

<p align="center">
  <a href="https://github.com/Lamn17/CoDAL"><img alt="GitHub" src="https://img.shields.io/badge/code-CoDAL-181717?logo=github"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white">
  <img alt="uv" src="https://img.shields.io/badge/package_manager-uv-DE5FE9">
  <img alt="Backbone" src="https://img.shields.io/badge/backbone-CLIP-0A7">
</p>

CoDAL is an active-learning strategy for adapting CLIP with a limited annotation
budget. It calibrates adapted text predictions with CEC's class-wise top-N
prior, builds a separate image branch from fixed zero-shot predictions, and
weights cross-modal disagreement by how likely the uncertainty is to be
resolved. It then chooses a batch that covers uncertain regions beyond what
the labeled set already covers.

This repository contains the experiment runner, prompt-learning trainers,
selection strategies, and YAML configurations for CoDAL and comparison
methods.

## Highlights

- **CoDAL acquisition:** reducible cross-modal uncertainty and conditional
  facility-location coverage.
- **Prompt-learning routes:** CoOp, MaPLe, and APT with CLIP ViT-B/16 in the
  supplied configurations.
- **Comparison configurations:** CEC, CBSQ, ALFA-Mix, BADGE, CoreSet, Entropy,
  GCNAL, and Random.
- **Reproducible environment:** dependencies in `pyproject.toml`, locked in
  `uv.lock`.
- **Dataset format:** `torchvision.datasets.ImageFolder` `train` and `test`
  directories.

## Repository Layout

```text
CoDAL/
├── configs/
│   ├── codal/                 # CoDAL: CoOp, MaPLe, APT
│   ├── cec/                   # CEC comparison configs
│   ├── .../                   # Other comparison strategies
│   └── _datasets.json         # Dataset prompt templates
├── scripts/                   # Experiment and analysis scripts
├── src/
│   ├── datasets/
│   ├── engine/
│   ├── models/
│   └── strategies/
│       └── codal.py
├── main.py
├── pyproject.toml
└── uv.lock
```

## Installation

Install [`uv`](https://docs.astral.sh/uv/) if needed, then clone the repository
and install the locked dependencies:

```bash
git clone https://github.com/Lamn17/CoDAL.git
cd CoDAL
uv sync
```

Python 3.12 or newer is required. CLIP weights are downloaded to `./models`
when first needed.

## Dataset Preparation

Datasets use `torchvision.datasets.ImageFolder`. Point `data.root` to a
directory with `train` and `test` splits and one subdirectory per class:

```text
datasets/DTD/
├── train/
│   ├── banded/
│   ├── blotchy/
│   └── ...
└── test/
    ├── banded/
    ├── blotchy/
    └── ...
```

Set the dataset name and root in a YAML configuration:

```yaml
data:
  dataset_name: "DTD"
  root: "datasets/DTD"
```

`data.dataset_name` selects a prompt template from `configs/_datasets.json`
when a matching name is available.

## Quick Start

Run CoDAL with CoOp, MaPLe, or APT:

```bash
uv run python main.py --config configs/codal/coop.yaml
uv run python main.py --config configs/codal/maple.yaml
uv run python main.py --config configs/codal/apt.yaml
```

Run the CEC comparison configuration:

```bash
uv run python main.py --config configs/cec/coop.yaml
```

`scripts/run_experiment.py` is also a single-run entry point:

```bash
uv run python scripts/run_experiment.py --config configs/codal/coop.yaml
```

## Useful Overrides

Override nested YAML values with dot notation on the command line:

```bash
uv run python main.py --config configs/codal/coop.yaml --training.device cpu
uv run python main.py --config configs/codal/coop.yaml --active_learning.budget_per_round 0.02 --active_learning.num_rounds 5
uv run python main.py --config configs/codal/coop.yaml --data.dataset_name EuroSAT --data.root datasets/EuroSAT
uv run python main.py --config configs/codal/coop.yaml --logging.interval 20
```

The budget is a fraction of the training set by default; `0.02` means 2% per
round.

## Configuration Guide

Each experiment is controlled by a YAML file. The CoOp configuration includes:

```yaml
model:
  backbone: "ViT-B/16"
  method: "coop"               # coop, maple, or apt

training:
  epochs: 200
  batch_size: 32
  learning_rate: 0.002
  device: "cuda:0"

active_learning:
  strategy: "codal"
  num_rounds: 5
  budget_per_round: 0.01
  reinit_each_round: true
  codal_N: 10

data:
  dataset_name: "DTD"
  root: "datasets/DTD"
  seed: 1
```

`codal_N` sets the number of highest-confidence predictions used to estimate
each class prior. Prototype shrinkage uses one fixed pseudo-count. The image
temperature is fitted automatically in each query round.

| Config | Query strategy | Prompt-learning route |
| --- | --- | --- |
| `configs/codal/coop.yaml` | CoDAL | CoOp |
| `configs/codal/maple.yaml` | CoDAL | MaPLe |
| `configs/codal/apt.yaml` | CoDAL | APT |
| `configs/cec/coop.yaml` | CEC | CoOp |
| `configs/cec/maple.yaml` | CEC | MaPLe |
| `configs/cec/apt.yaml` | CEC | APT |

Other strategy configurations follow the same `configs/<strategy>/<method>.yaml`
layout.

## CoDAL Method Summary

At each query round, CoDAL:

1. Calibrates the adapted text posterior with CEC's class-wise top-N prior.
2. Builds image prototypes from frozen zero-shot predictions over the
   unlabeled pool, shrinking labeled class means toward those prototypes.
3. Fits the image-branch temperature so its mean prediction entropy matches
   the calibrated text branch.
4. Computes Jensen-Shannon disagreement between the two branches and discounts
   uncertainty shared by both branches.
5. Greedily selects a batch that maximizes uncertainty-weighted feature
   coverage beyond the coverage of labeled examples.

The supplied CoDAL configurations use this utility and conditional coverage.
Selection uses the whole unlabeled pool without a K-Means or medoid step.

## Outputs and Checkpoints

By default, each run writes:

```text
outputs/<config_name>/<dataset_name>/seed_<seed>/
├── config.json
├── summary.json
└── round_###/
    └── metrics.json
```

With `checkpoint.enabled: true`, resumable round checkpoints are written to:

```text
checkpoints/<config_name>/<dataset_name>/seed_<seed>/round_###.pt
```

Set `checkpoint.enabled: false` in the YAML file to disable checkpoints. The
effective `<config_name>` can include suffixes derived from configuration
options.

## Reproducibility Notes

- The supplied CoDAL configurations use a 1% annotation budget per round and
  five active-learning rounds.
- Set the experiment seed with `data.seed`.
- The supplied configurations default to `cuda:0`; use
  `--training.device cpu` if running without a compatible GPU.
- The first run may download CLIP weights to the local `models/` directory.

## Troubleshooting

**`Split directory not found`**

Check that `data.root` contains both `train/` and `test/` directories.

**CLIP download fails**

Check network access and write permission for the local `models/` directory.

**CUDA driver warning**

Use `--training.device cpu` or install a PyTorch/CUDA build compatible with
your NVIDIA driver.

## Acknowledgements

This implementation uses CLIP vision-language representations and prompt
learning with CoOp, MaPLe, and APT. Its class-prior correction follows CEC.
