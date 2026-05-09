# Stochastic TSP Comparison Project

This project compares three approaches for solving small Travelling Salesman Problem (TSP) instances with uncertain travel times:

1. **Dynamic Programming (DP)**: exact fixed-route planner using Held-Karp.
2. **A2C**: learning agent trained by interacting with the stochastic TSP environment.
3. **Heuristic**: non-learning traffic-aware greedy/lookahead policy.

The main final experiment is in `EXP_ALL.py`. It runs all three agents on the same two TSP instances and evaluates them under the same realized traffic seeds.

---

## 1. Project structure

### Main experiment files

| File | Purpose |
|---|---|
| `EXP_ALL.py` | Main unified experiment. Defines the two final TSP instances, trains/solves DP and A2C, evaluates DP/A2C/Heuristic under stochastic realized traffic, prints summaries, and saves results. This is the recommended entry point for the final comparison. |
| `Experiment.py` | Older/main entry point for DP-focused experiments and broader policy-based experiment configuration. Useful for testing DP, scaling experiments, and earlier training configurations. |
| `TSP_train_classic_DP.py` | Helper functions for classic DP experiments. Builds Held-Karp DP tables, runs deterministic and uncertain DP experiments, and supports averaging DP tables over repeated uncertain runs. |
| `TSP_train_A2C.py` | Step-based A2C training loop for TSP. Runs episodes, collects trajectories, calls the A2C update, logs returns, and includes utilities for saving/loading A2C learning curves. |
| `facilitation_functions.py` | Utility functions for experiment pipelines, Excel saving/loading, result formatting, curve processing, and job construction for larger experiment runs. |

### Environment and agents

| File | Purpose |
|---|---|
| `Environment.py` | Defines `TSPEnvironment` / `StochasticTSPEnvironment`. It stores the base duration matrix, uncertainty matrix, deterministic model tables, and optional realized stochastic feedback for online interaction. |
| `TSP_Base_Agent.py` | Minimal base class for TSP agents. Stores the environment, number of cities, duration matrix, and common solution fields. |
| `TSP_DP_Agent.py` | Exact Held-Karp DP solver. Supports bottom-up and top-down dynamic programming and can recover optimal tours. |
| `TSP_Policy_Base_Agent.py` | Shared base class for policy-gradient TSP agents. Builds actor/critic neural networks, samples actions, rolls out episodes, and provides greedy evaluation utilities. |
| `TSP_A2C_Agent.py` | Advantage Actor-Critic agent. Uses an actor network for city-selection actions and a value critic with n-step bootstrapped returns. |
| `TSP_Heuristic_Agent.py` | Lightweight non-learning heuristic. Scores feasible next-city actions using base travel cost, traffic risk, one-step lookahead, and return-to-depot penalty. |

### Support files

| File | Purpose |
|---|---|
| `functions.py` | Neural-network definitions (`Policy_NN`, `Value_NN`), plotting helpers, and shared training/repetition utilities. |
| `Helper.py` | Plotting, smoothing, progress-bar, and helper utilities used by training/experiment scripts. |
| `mylibrary.py` | General TSP helper functions: random duration/uncertainty matrix generation, tour formatting, tour cost, subset generation, and matrix printing. |

---

## 2. How to run the code

### Install dependencies

Use a Python environment with the common scientific stack installed:

```bash
pip install numpy torch tqdm matplotlib pandas openpyxl scipy
```

Some auxiliary plotting/data-loading functions may use additional packages depending on which older scripts you run, but the final `EXP_ALL.py` experiment mainly needs `numpy`, `torch`, and standard Python libraries, plus the project files.

### Run a quick smoke test

```bash
python EXP_ALL.py --quick
```

This runs a small version of the final experiment:

- 3 stochastic evaluation runs per instance.
- 100 A2C training timesteps for the 4-node instance.
- 150 A2C training timesteps for the 5-node instance.
- Output folder: `Results_EXP_ALL_quick/`.

### Run the default final experiment

```bash
python EXP_ALL.py
```

Default settings:

- 20 stochastic evaluation runs per instance.
- 1000 A2C training timesteps for the 4-node instance.
- 1500 A2C training timesteps for the 5-node instance.
- Output folder: `Results_EXP_ALL/`.

### Run with custom settings

```bash
python EXP_ALL.py --runs 50 --seed 123 --a2c4 3000 --a2c5 5000 --out MyResults
```

Arguments:

| Argument | Meaning |
|---|---|
| `--quick` | Run a fast smoke test. |
| `--runs N` | Number of stochastic evaluation runs per instance. |
| `--seed S` | Base random seed. |
| `--out DIR` | Output directory. |
| `--a2c4 N` | A2C training timesteps for the 4-node instance. |
| `--a2c5 N` | A2C training timesteps for the 5-node instance. |

### Output files

After running `EXP_ALL.py`, the output directory contains:

| File | Meaning |
|---|---|
| `config.json` | Experiment configuration used for the run. |
| `summary.csv` | Aggregated comparison table by instance and agent. |
| `solutions.csv` | Simple per-run routes and total costs. |
| `solutions_detailed.json` | Detailed per-step records, including rewards, actions, realized edge information, and agent metadata. |
| `Example_4_nodes/` | Saved DP solution and A2C model for the 4-node instance. |
| `Example_5_nodes/` | Saved DP solution and A2C model for the 5-node instance. |

---

## 3. Final experiment instances

`EXP_ALL.py` uses two fixed examples.

### Instance 1: `Example_4_nodes`

Base duration matrix:

```text
[[ 0,  8, 13, 16],
 [ 8,  0,  4,  7],
 [13,  4,  0,  8],
 [16,  7,  8,  0]]
```

Potential uncertainty matrix:

```text
[[0, 9.1, 1.8, 8.0],
 [2.7, 0, 8.4, 4.3],
 [9.0, 1.7, 0, 2.2],
 [7.4, 6.2, 4.0, 0]]
```

Uncertain routes:

```text
(1, 2), (1, 3)
```

The city numbers here are 1-indexed. Internally, Python arrays are 0-indexed.

### Instance 2: `Example_5_nodes`

Base duration matrix:

```text
[[ 0, 10, 12, 19,  8],
 [10,  0,  5,  7, 11],
 [12,  5,  0,  9,  7],
 [19,  7,  9,  0,  3],
 [ 8, 11,  7,  3,  0]]
```

Potential uncertainty matrix:

```text
[[0, 2.0, 4.6, 9.0, 2.7],
 [3.1, 0, 6.0, 1.3, 6.0],
 [2.5, 4.8, 0, 3.2, 1.9],
 [9.0, 6.4, 2.1, 0, 4.3],
 [5.1, 3.0, 1.8, 8.4, 0]]
```

Uncertain routes:

```text
All directed non-diagonal roads.
```

That means traffic uncertainty may appear on every directed edge except self-loops.

---

## 4. Environment interaction and random feedback

The environment has two modes.

### Deterministic/fixed mode

When `use_realized_feedback=False`, `env.step(action)` uses the base duration matrix. This keeps the old DP logic stable because DP assumes a fixed cost matrix.

### Realized stochastic feedback mode

When `use_realized_feedback=True`, the environment samples a hidden realized duration matrix on reset:

```text
realized_duration = base_duration + realized_delay
```

For the default `uniform` delay distribution:

```text
realized_delay_ij ~ Uniform(0, potential_uncertainty_ij)
```

but only for active uncertain routes. Non-active routes have zero realized delay.

At every step, the reward is the negative realized travel cost:

```text
reward = -actual_edge_cost
```

At the final visited city, the environment also adds the realized cost of returning to the depot.

Important detail: the current implementation samples one realized traffic matrix per episode/reset, not a new independent delay at every edge. So every step receives realized feedback, but the hidden traffic realization is fixed within that episode.

### How each agent interacts with the environment

| Agent | Planning/training environment | Evaluation environment | Random feedback? | Why |
|---|---|---|---|---|
| DP | Fixed expected planning matrix | Realized stochastic env | No during planning; yes during evaluation | DP needs a fixed matrix to solve exactly. In evaluation, its fixed route is tested under the same realized traffic conditions as the other agents. |
| A2C | Realized stochastic env | Realized stochastic env | Yes | A2C is a learning agent, so it should learn from the actual reward signal produced by stochastic travel times. |
| Heuristic | No training | Realized stochastic env | Yes during execution | The heuristic chooses actions step by step using known base costs and traffic-risk information, then receives realized travel-cost feedback from the environment. |

---

## 5. Basic mechanisms of the three agents

### 5.1 DP agent

The DP agent uses the Held-Karp algorithm for exact TSP planning.

It treats the problem as a fixed-cost optimization problem. In bottom-up form, the DP state is:

```text
(S, l)
```

where:

- `S` is the set of already visited non-depot cities,
- `l` is the current/last city,
- the DP value is the minimum cost to start at depot city `0`, visit all cities in `S`, and end at `l`.

The recurrence is:

```text
C(S, l) = min over m in S \ {l} of C(S \ {l}, m) + dist[m][l]
```

After all cities are visited, the solver adds the cost of returning to depot city `0` and recovers the optimal tour.

In `EXP_ALL.py`, DP does not train. Its “training” stage is simply:

1. Build an expected planning matrix: base cost plus expected traffic delay.
2. Solve this fixed matrix with Held-Karp.
3. Save the resulting route.
4. Evaluate that fixed route under many realized stochastic traffic matrices.

### 5.2 A2C agent

A2C stands for Advantage Actor-Critic.

It uses two neural networks:

- **Actor**: outputs logits for possible next-city actions.
- **Critic**: estimates the value of the current state.

At each step:

1. The environment gives a 4-dimensional observation: current location, state index, fraction of visited cities, and normalized accumulated cost.
2. The actor chooses the next city.
3. `EXP_ALL.py` masks already-visited cities so the actor only selects valid next-city actions.
4. The environment returns the next observation and realized reward.
5. A2C stores `(state, action, reward, next_state, done)`.

After an episode, A2C computes an n-step bootstrapped target:

```text
q_hat_t = r_t + gamma r_{t+1} + ... + gamma^n V(next_state)
```

Then it computes the advantage:

```text
advantage = q_hat_t - V(state_t)
```

The critic is updated to reduce squared advantage error. The actor is updated to increase the probability of actions with positive advantage and decrease the probability of actions with negative advantage.

### 5.3 Heuristic agent

The heuristic agent does not train.

At each state, it enumerates all feasible next-city actions and assigns each one a score. Larger score is better. Its estimated cost contains:

1. Immediate base travel cost from the current city to the candidate next city.
2. A risk penalty for possible traffic on that edge.
3. A simple one-step lookahead term, preferring choices that leave a cheap onward move.
4. A weak return-to-depot term, discouraging endings far from the depot.

The score is essentially the negative of this estimated cost:

```text
score(action) = -estimated_cost(action)
```

The heuristic selects the feasible action with the highest score. It does not know the exact realized delay before taking the edge; it only uses base costs and uncertainty/risk information. After selecting the edge, the environment returns the realized travel cost as feedback.

---

## 6. Notes on interpretation

- Total cost in the output is `-total_return`, because rewards are negative travel costs.
- DP is exact only for the fixed planning matrix it solves. It is not adaptive during stochastic evaluation.
- A2C and Heuristic interact online with the environment, but only A2C learns from experience.
- The final comparison is fair in the sense that DP, A2C, and Heuristic are evaluated using the same random seed for each evaluation run of each instance.
- The default random feedback model is episode-level stochastic traffic: one hidden realized matrix is sampled at reset, then used for all steps in that episode.
