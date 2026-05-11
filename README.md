# Stochastic TSP with Random Traffic Delay

This project studies an extended Travelling Salesman Problem (TSP) where travel time can contain random traffic delay. The goal is to compare planning methods, reinforcement learning, and a simple heuristic under the same stochastic evaluation environment.

The code is organized so that experiments are selected by **instance id**, not by hard-coded matrix size. Once an instance is selected, the environment, agents, training loop, value iteration, classic dynamic programming, heuristic, and evaluation all adapt automatically to the number of nodes.

## 1. Problem, environment, and methods

### Environment

Each TSP instance contains three main components:

```text
distance_matrix      base deterministic travel time between nodes
max_delay_matrix     maximum possible random delay between nodes
uncertain_routes     directed edges where random delay is active
```

The delay model is uniform by default:

```text
delay(i, j) ~ Uniform(0, max_delay_matrix[i, j])
```

Only edges listed in `uncertain_routes` can receive delay. This design allows the same map and same delay distribution to be tested under different traffic conditions by changing only where delay is active.

A state is the current city plus the set of visited cities. An action selects the next unvisited city. An episode is one complete tour that starts at the depot, visits every city once, and returns to the depot.

### Compared methods

**Value Iteration (VI)** solves the expected stochastic control problem. It has access to the transition model and the delay distribution, so it optimizes the expected total tour cost.

**Classic DP** is the deterministic Held-Karp TSP solver. It solves only the base `distance_matrix`, then its fixed route is evaluated in the same random-feedback environment as the other methods.

**RL methods** are policy-gradient agents trained by interaction with the random-feedback environment. Supported methods are:

```text
REINFORCE
AC
A2C
```

Training is step-budgeted and episode-updated: the total number of environment steps is controlled by `--timesteps`, and the policy update is applied after each completed tour.

**Heuristic** is a non-learning risk-aware policy. It sees the base matrix and which roads may have delay, but it does not know the realized random delay before choosing the next city.

## 2. Project structure

```text
env.py                 stochastic TSP environment
instances.py           built-in instances and JSON instance loader
value_iteration.py     expected-model Bellman value iteration
classic_DP.py          deterministic Held-Karp DP solver
RL_policy_based.py     REINFORCE, AC, and A2C agents
RL_trainer.py          general RL training and evaluation loop
heuristic.py           risk-aware heuristic baseline
helper.py              multi-seed RL experiments and learning-curve plotting
EXP_ALL.py             final fair comparison experiment
EXP_RL.py              RL training and hyperparameter-sweep experiment
README.md              project documentation
```

Built-in instances are indexed by number:

```text
1  Example_4_nodes                         original 4-node assignment case
2  Example_5_nodes                         original 5-node lecture case
3  Capacity_6_delay_between_3_nodes        6 nodes, delay among nodes {2,3,4}
4  Capacity_10_delay_between_4_nodes       10 nodes, delay among nodes {3,5,7,9}
```

List available instances with:

```bash
python EXP_ALL.py --list-instances
```

## 3. Running the code

Use `--quick` first to check that the installation and scripts work:

```bash
python EXP_ALL.py --quick
python EXP_RL.py --quick
```

> **Windows note.** The commands below are written as one-line commands so they work in Windows Terminal, PowerShell, Command Prompt, macOS, and Linux. If you split a command across lines, use PowerShell backticks (`` ` ``), Command Prompt carets (`^`), or Bash backslashes (`\`).

### 3.1 `EXP_ALL.py`: fair method comparison

`EXP_ALL.py` is the final comparison script. It trains the selected RL method, solves the VI and classic DP baselines, evaluates all methods on the same repeated random environments, and prints only fair evaluation results plus the solutions/routes used by the methods.

Default run:

```bash
python EXP_ALL.py
```

By default, this runs the fair comparison on all built-in instances using the default RL method and default training/evaluation settings. For larger instances, especially the 10-node instance, this may take longer because VI and classic DP scale exponentially with the number of nodes.

Run one selected instance:

```bash
python EXP_ALL.py --instances 3
```

Run selected instances:

```bash
python EXP_ALL.py --instances 1 3 4
```

Choose the RL method:

```bash
python EXP_ALL.py --instances 3 --method A2C
python EXP_ALL.py --instances 3 --method AC
python EXP_ALL.py --instances 3 --method REINFORCE
```

Control RL training length:

```bash
python EXP_ALL.py --instances 3 --method A2C --timesteps 10000
```

Control repeated stochastic evaluation:

```bash
python EXP_ALL.py --instances 3 --runs 100 --seed 42
```

The repeated evaluation is controlled by `--runs` and `--seed`. Run `k` uses:

```text
evaluation_seed = seed + 10000 + k
```

Every method receives the same evaluation seed for the same run, so the comparison is fair.

Use a custom output directory:

```bash
python EXP_ALL.py --instances 3 --timesteps 10000 --runs 50 --out Results_EXP_ALL_test
```

Disable model saving:

```bash
python EXP_ALL.py --instances 3 --no-save-models
```

Typical final-comparison command:

```bash
python EXP_ALL.py --instances 3 4 --method A2C --timesteps 20000 --runs 100 --seed 42
```

### 3.2 `EXP_RL.py`: RL training and HPO curves

`EXP_RL.py` is for checking whether RL is learning and for comparing RL hyperparameter settings. It runs one hyperparameter sweep per command. Each configuration is trained on multiple independent seeds, saved to CSV, and plotted as a mean learning curve with a variance band. The VI expected return is included as the benchmark line.

Default run:

```bash
python EXP_RL.py
```

By default, this runs an A2C actor-learning-rate sweep on the default instance, using several seeds. It is more than a smoke test; it trains multiple agents.

Run an A2C actor learning-rate sweep:

```bash
python EXP_RL.py --instance 3 --method A2C --sweep actor_lr --actor-lrs 0.0001 0.001 0.01 --timesteps 10000 --seeds 0 1 2 3 4
```

Run an AC critic learning-rate sweep:

```bash
python EXP_RL.py --instance 3 --method AC --sweep critic_lr --critic-lrs 0.0003 0.001 0.003 --timesteps 10000 --seeds 0 1 2 3 4
```

Run a REINFORCE actor-network sweep:

```bash
python EXP_RL.py --instance 3 --method REINFORCE --sweep actor_hidden --actor-hidden 32 32,32 64,64 --timesteps 10000 --seeds 0 1 2 3 4
```

Run an A2C n-step sweep:

```bash
python EXP_RL.py --instance 3 --method A2C --sweep n_step --n-step-values 1 3 5 10 --timesteps 10000
```

Available sweep targets:

```text
actor_lr
critic_lr
actor_hidden
critic_hidden
entropy
gamma
n_step
```

Non-swept hyperparameters can be controlled with base arguments:

```text
--base-actor-lr
--base-critic-lr
--base-actor-hidden
--base-critic-hidden
--base-gamma
--base-entropy
--base-n-step
```

Example: test actor network layers while fixing the critic learning rate and entropy coefficient:

```bash
python EXP_RL.py --instance 4 --method A2C --sweep actor_hidden --actor-hidden 32,32 64,64 128,128 --base-critic-lr 0.003 --base-entropy 0.01 --timesteps 20000 --seeds 0 1 2 3 4
```

Example: test different discount factors for AC:

```bash
python EXP_RL.py --instance 3 --method AC --sweep gamma --gamma-values 0.95 0.99 1.0 --timesteps 10000
```

## 4. Adding new instances

New instances can be added directly in `instances.py` or loaded from JSON.

A JSON instance should contain at least an id and a distance matrix. A full stochastic instance should include a max-delay matrix and uncertain routes:

```json
{
  "instances": [
    {
      "id": "5",
      "name": "My_10_node_case",
      "distance_matrix": [[0, 1], [1, 0]],
      "max_delay_matrix": [[0, 0.5], [0.5, 0]],
      "uncertain_routes": [[1, 2], [2, 1]],
      "delay_distribution": "uniform"
    }
  ]
}
```

Run a custom instance with:

```bash
python EXP_ALL.py --instance-file instances.json --instances 5 --timesteps 10000 --runs 100
```

or use it for RL/HPO:

```bash
python EXP_RL.py --instance-file instances.json --instance 5 --method A2C --sweep actor_lr
```

## 5. Recommended workflow

First check the scripts:

```bash
python EXP_ALL.py --quick
python EXP_RL.py --quick
```

Then inspect available instances:

```bash
python EXP_ALL.py --list-instances
```

Then run RL sanity checks with `EXP_RL.py`:

```bash
python EXP_RL.py --instance 3 --method A2C --sweep actor_lr --timesteps 10000 --seeds 0 1 2 3 4
```

Finally run fair method comparison with `EXP_ALL.py`:

```bash
python EXP_ALL.py --instances 3 4 --method A2C --timesteps 20000 --runs 100 --seed 42
```
