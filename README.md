# DDORWA — Data-Driven Optimization of Routing With Aleatoric/epistemic uncertainty

Reinforcement-learning study on a **stochastic Travelling Salesman Problem**
(A2C / PPO / SAC vs. exact dynamic programming and a Pointer-Network baseline).
A TSP instance is defined by three matrices held on the environment:

- `duration_matrix` (D) — deterministic base edge durations,
- `uncertainty_inclusion_matrix` (I) — which edges carry uncertainty,
- `potential_uncertainty_matrix` (U) — per-edge upper bound of the noise.

## Disk reuse and instance matching

Results (`data sheets/<ALGO>.xlsx`) and network checkpoints
(`Checkpoints/TSP/<ALGO>/`) are reused across runs only when they were produced
for the **same instance**. On top of the existing matching rules (project
config + per-sheet hyperparameters for Excel; `n_actions` + architecture for
checkpoints), every disk load also keys on the three instance-defining matrices
above:

- the full D / I / U matrices are stored as text (provenance) and compared via a
  **SHA1 hash signature**;
- **Excel results** are always matched on the matrix hash;
- **checkpoints** are matched on the matrix hash when
  `checkpoints.match_training_matrices` is `True` (default), so a saved
  actor/critic is reused only if it was trained on the same instance — enforced
  even under loose / Net2Net-resize matching.

---

## Bundled submodule: `TSP-DRL_Bello` — fork modifications

The `TSP-DRL_Bello/` submodule is the Pointer-Network baseline ("Bello").

**Original (upstream) repository:** `ci-ke/TSP-DRL_Bello` —
<https://github.com/ci-ke/TSP-DRL_Bello> (itself a typed/refactored fork of
Rintaro Kobayashi's original implementation `Rintarooo/TSP_DRL_PtrNet` —
<https://github.com/Rintarooo/TSP_DRL_PtrNet>, a PyTorch implementation of
Bello et al. 2016, *Neural Combinatorial Optimization with Reinforcement
Learning*, <https://arxiv.org/abs/1611.09940>).

This project's fork (`amomen9/TSP-DRL_Bello`) diverges from upstream at commit
`147ad84` ("pass mypy check"). Every change made since that fork commit is
listed below (the same report is kept in the submodule's own README).

### 1. Checkpoint save location (commit `b8fe271`)

- **`config.py`** — `model_dir` now defaults to
  `<project_root>/Checkpoints/TSP-DRL_Bello/` (via the new `DEFAULT_MODEL_DIR`)
  instead of `./Pt/`, so trained actors land in the parent project's central
  checkpoint tree.
- **`train.py`** — comment updated for the new default model directory.
- **`Csv/1113_12_12_train20_param.csv`** — regenerated parameter log.

### 2. Learning from a duration matrix (current change set)

Lets the same Pointer Network train/infer on a fixed, possibly **asymmetric**
duration matrix (a DDORWA instance) instead of only random 2-D Euclidean
coordinates, while leaving the original coordinate behaviour intact and keeping
coordinates available for plotting. All changes are **additive and
backward-compatible**: with the default `input_dim = 2` every original code path
behaves exactly as before.

- **`config.py`** — new hyperparameter `input_dim` (default `2`) with a
  `-id/--input_dim` CLI flag and a backward-compat guard. `2` = original
  `(x, y)` coordinate encoder; `2*city_t` = duration-matrix encoder.
- **`actor.py` (`PtrNet1`)** / **`critic.py` (`PtrNet2`)** — the input embedding
  is now `nn.Linear(cfg.input_dim, cfg.embed)`; with `input_dim = 2` the
  architecture is identical to the original.
- **`env.py` (`Env_tsp`)** — additive methods (coordinate methods untouched):
  `set_duration_matrix(D)`; `matrix_node_features` (per city: outgoing **row**
  concat incoming **column** → `(city_t, 2*city_t)`); `stack_matrix_nodes`
  (batch of one fixed instance); `stack_l_matrix` (**directed** tour cost
  `Σ D[t_i, t_{i+1}] + D[t_last, t_0]`).

**Symmetric-equivalence guarantee:** for a symmetric input matrix the directed
objective and mirrored node features coincide with the undirected/coordinate
formulation, so the modified Bello optimises the same problem the original did
(verified numerically against the original Euclidean `stack_l_fast`).

### Parent-side integration

Setting `global_config['baseline_model'] = 'Bello'` runs the baseline through the
main experiment runner ([Library/Library_bello_baseline.py](Library/Library_bello_baseline.py)):

- **Trains on the same fixed `duration_matrix`** under the main-repo standards
  (`eval_interval`, `n_timesteps`, `n_repetitions`, `max_episode_length`,
  `base_seed`) with Bello's immutable hyperparameters; `n_repetitions`
  independent retrainings are aggregated into one mean **benchmark curve** drawn
  against the RL learning curves. Bello's `steps` budget is mapped onto the
  shared env-step x-grid so the curve overlays the RL curves.
- **Disk reuse** mirrors the other algorithms: results are saved to / loaded
  from `data sheets/BELLO.xlsx` and per-rep actors to `Checkpoints/TSP/BELLO/`,
  matched on the project config, the instance-matrix hash and the per-sheet
  hyperparameters. For Bello `use_existing_disk_data` is **always honoured as
  True** — a matching workbook short-circuits retraining regardless of the global
  flag.
- **Plotting** reconstructs 2-D coordinates from the best tour found, via the
  route-preserving symmetrisation + classical-MDS embedding in
  [Library/Library_bello_plot.py](Library/Library_bello_plot.py)
  (`<plots>/BELLO_route_reconstructed.png`). This coordinate reconstruction is a
  reusable utility and works for any algorithm's found route.
