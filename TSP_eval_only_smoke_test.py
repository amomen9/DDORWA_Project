import numpy as np

from Environment import TSPEnvironment
from TSP_use_trained_model import evaluate_trained_model_on_matrices


def main():
    # Keep this identical to Experiment.py's lecture-style 5-city instance
    duration_mat = np.array(
        [
            [0, 11, 5, 9, 23],
            [11, 0, 23, 3, 15],
            [5, 23, 0, 21, 10],
            [9, 3, 21, 0, 9],
            [23, 15, 10, 9, 0],
        ],
        dtype=float,
    )

    # Use a zero-uncertainty setting so DP matrices are well-defined and consistent.
    # This keeps the rollout fast and avoids any DP-table initialization.
    dp_env = TSPEnvironment(
        n_cities=5,
        duration_matrix=duration_mat,
        potential_uncertainty_matrix=None,  # let env generate one
        uncertain_routes=[(1, 2), (1, 3), (1, 4)],
        uncertainty_scale=0.0,
        uncertainty_symmetric=True,
        initialize_dp_table=False,
        initialize_noise=False,
        seed=0,
    )

    # Choose an algo whose checkpoints exist in your repo
    algo_name = "SAC"

    # Fallback only; checkpoint payload should override this.
    actor_hidden_nn = np.asarray([64, 64], dtype=np.int32)

    model_rows, model_best_tour, eval_summary = evaluate_trained_model_on_matrices(
        dp_env=dp_env,
        algo_name=algo_name,
        actor_hidden_nn=actor_hidden_nn,
        n_use_trained_model=5,
        action_selection_method="argmax",
        reseed_seed=None,
    )

    print(f"\n[SMOKE TEST] algo={algo_name}")
    print("Best tour:", model_best_tour)
    print("Eval summary:", eval_summary)
    print("First model row:", model_rows[0] if model_rows else None)


if __name__ == "__main__":
    main()
