# Returns summary - mean/std across all repetitions and eval points (n_repetitions=10)

| Algorithm | Setting | Mean (all) | Std (all) | Mean (last 10%) | Std (last 10%) | N (all) | N (last) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A2C | A2C, γ:0.999, A-α:3.5e-4, C-β:0.01, A-NN:[64,64], Full-Ep:✓ | -618.294 | 75.101 | -623.511 | 72.210 | 20,000 | 2,000 |
| PPO | PPO, γ:0.99, A-α:3e-4, A-NN:[128,128], Full-Ep:✓, $λ_{GAE}$:0.96 | -531.690 | 65.609 | -528.035 | 69.020 | 20,000 | 2,000 |
