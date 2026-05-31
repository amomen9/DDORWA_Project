# Returns summary - mean/std across all repetitions and eval points (n_repetitions=10)

| Algorithm | Setting | Mean (all) | Std (all) | Mean (last 10%) | Std (last 10%) | N (all) | N (last) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A2C | A2C, γ:0.999, A-α:0.00035, C-β:0.01, A-NN:[64,64], Full-Ep:True | -597.722 | 39.306 | -599.098 | 40.338 | 2,000 | 200 |
| PPO | PPO, γ:0.99, A-α:0.0003, A-NN:[128,128], Full-Ep:True, $λ_{GAE}$:0.96 | -556.643 | 42.107 | -538.736 | 30.941 | 2,000 | 200 |
