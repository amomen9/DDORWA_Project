# CartPole-v1 A2C — Comparative Study

Repository for the Reinforcement Learning course assignment (Leiden University) — **policy-gradient and actor-critic methods on CartPole-v1**.

## Overview

This project implements and evaluates **Advantage Actor-Critic (A2C)** for the [Gymnasium CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/) environment.

The experiment pipeline is driven by `Experiment.py`, which defines the global run settings and algorithm-specific hyperparameters.

## Environment

- **Task:** CartPole-v1
- **Framework:** Gymnasium
- **Primary libraries:** NumPy, SciPy, Matplotlib, Pandas, OpenPyXL, tqdm, PyTorch
- **Output style:** plots, spreadsheets, and optional animations
- **Default benchmark source:** `benchmark_curve = 1` with benchmark name `Baseline`

The project is configured to reuse existing disk data when available, which keeps repeated experiment runs fast and reproducible.

## Project Structure

- `Experiment.py` — main experiment entrypoint and hyperparameter configuration
- `functions.py` — core experiment execution utilities
- `facilitation_functions.py` — result extraction, Excel helpers, and job-building utilities
- `Helper.py` — shared helper functions
- `Agent.py` — agent logic used by the training pipeline
- `Environment.py` — environment wrapper / interaction logic
- `A2C.py` — advantage actor-critic implementation
- `assignment2_repo/` — legacy assignment code reused for comparison and supporting utilities
- `Assignment_3.pdf` — assignment statement
- `requirements.txt` — Python dependencies
- `A2C algorithm from book.png` — reference figure
- `test_anim.gif` — example animation artifact

## Architecture & Implementation Details

### Neural Network Modules

The policy and value function approximators are defined for A2C and use compact multilayer perceptrons tuned for CartPole-v1:

- **A2C:** actor network `[64, 64]`, critic network `[128, 128]`

### Training Loop

The algorithm module handles its own learning updates, while the shared experiment pipeline coordinates repeated runs, logging, smoothing, and benchmarking. The training loop is parameterized through the dictionaries in `Experiment.py`, so experiments can be reproduced or swept with minimal code changes.

### Target Network

Target network updates are used where applicable:

- **A2C:** `TN_step = 10`

## Hyperparameters (Optimal Configuration)

### Global Parameters

| Parameter | Value |
|---|---:|
| `benchmark_curve` | `1` |
| `benchmark_name` | `Baseline` |
| `n_repetitions` | `5` |
| `plot_smoothing_window` | `[1, 101, 201, 251, 351]` |
| `curve_confidence_interval` | `0.6` |
| `curve_shaded_area_opacity` | `0.05` |
| `use_existing_disk_data` | `True` |
| `curve_plot` | `False` |
| `animation_plot` | `False` |
| `n_timesteps` | `1000000` |
| `eval_interval` | `250` |
| `max_episode_length` | `500` |
| `base_seed` | `42` |

### Advantage Actor-Critic (A2C)

| Parameter | Value |
|---|---:|
| `gamma` | `[0.99]` |
| `actor_lr` | `[0.0001]` |
| `actor_hidden_nn` | `[[64, 64]]` |
| `critic_lr` | `[0.01]` |
| `critic_hidden_nn` | `[[128, 128]]` |
| `TN_step` | `[10]` |

## Setup

### Prerequisites

- Python 3
- `pip`
- A working C/C++ build toolchain may be useful for some Python packages, depending on the platform

### Installation

```bash
git clone <repository-url>
cd <repository-directory>
pip install -r requirements.txt
```

### Dependencies

The project dependencies are listed in `requirements.txt`:

- `numpy>=1.26`
- `scipy>=1.11`
- `matplotlib>=3.8`
- `pandas>=2.2`
- `openpyxl>=3.1`
- `tqdm>=4.66`
- `gymnasium>=1.0`
- `torch>=2.2`
- `pillow>=10.0`

## Usage

### Run the Experiment

Run the experiment entrypoint directly:

```bash
python Experiment.py
```

### Test the Environment

The project is centered on the CartPole-v1 environment. A quick smoke test is to run the main experiment script and confirm the training pipeline starts correctly with the Gymnasium environment and dependencies installed.

### Visualize a Trained Policy

Set the plotting flags in `Experiment.py` to `True`:

- `curve_plot = True`
- `animation_plot = True`

This enables learning-curve visualization and optional CartPole animation output.

### Customize Experiments

Adjust the configuration dictionaries in `Experiment.py`:

- `global_config`
- `a2c_config`

This is the intended entry point for changing architectures, learning rates, target-network settings, or benchmark settings.

### PyTorch Compilation Settings

No custom compilation settings are required. The project runs in standard eager mode with the installed PyTorch version.

## Ablation Study Results

The repository is set up to generate experiment results automatically from the configuration in `Experiment.py`.

- Learning curves are produced from repeated runs.
- Existing `.xlsx` data can be reused from disk when `use_existing_disk_data = True`.
- Plots and optional animations are generated through the shared experiment pipeline.

If you rerun the experiments with different hyperparameters, the resulting curves and spreadsheet logs can be compared directly against the benchmark configuration.

## Key Design Decisions

- **Single configuration entrypoint:** all important run settings live in `Experiment.py`
- **Algorithm separation:** the A2C method has its own module for clarity and maintainability
- **Shared experiment tooling:** common logging, plotting, and Excel handling are centralized
- **Legacy assignment reuse:** supporting code from the previous assignment is preserved in `assignment2_repo/`
- **Reproducibility:** repeated runs use a fixed base seed and a consistent experiment structure

## License

No explicit license is provided in the repository. Treat the code as course assignment material unless a license is added later.