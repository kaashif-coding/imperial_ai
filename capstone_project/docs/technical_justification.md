# Technical justification

This document explains why the BBO strategy in this repo is built the way it is, which sources each choice comes from, and where it falls short. Where a choice is my own judgement and not taken from a paper, it says so.

## Summary

The strategy is Bayesian optimisation: fit a Gaussian process (GP) to the points evaluated so far, then pick the next query with an Upper Confidence Bound (UCB) rule. It suits the problem because each function allows only one query a week and each has 15 to 45 points. At that size a GP gives both a prediction and an honest uncertainty estimate at every candidate point, and UCB turns those two numbers into a decision.

## Design choices and their sources

| Choice in the code | Why | Source | Status |
|---|---|---|---|
| Gaussian process surrogate (`GaussianProcessRegressor`) | Works with very little data and gives uncertainty, which a point-estimate model cannot | Rasmussen and Williams, *Gaussian Processes for Machine Learning* (2006) | From the literature |
| Kernel chosen per function (RBF or Matern, sometimes with ARD) plus white noise | The kernel encodes how smooth the function is assumed to be; the noise term handles noisy outputs | Same book; Snoek, Larochelle and Adams (2012) | Round 7 onwards: chosen by leave-one-out cross-validation (`src/tune_kernels.py`). Rounds 1 to 6 used RBF for everything |
| Normalised outputs (`normalize_y=True`) | Outputs range from about 1e-100 to 5,000 across functions | Snoek et al. (2012) | From the literature |
| UCB acquisition: mean + beta x std | Simple, one setting controls exploration | Srinivas, Krause, Kakade and Seeger (2010) | Idea from the paper, but beta is fixed |
| Per-function beta (2.0 to 4.0) | More exploration where the model has less data per dimension | None | My own judgement, set by hand |
| Dense grid for 2D and 3D, 50,000 random points for 4D and above | A grid grows exponentially with dimensions (the curse of dimensionality) | General practice (see Brochu, Cora and de Freitas, 2010, and Frazier, 2018) | Pragmatic; not a proper acquisition optimiser |
| Ignore candidates within 0.02 of an earlier query | The model kept re-picking my best points, which wastes a query | None | My own fix, found in round 5 |

## Libraries

- **NumPy** for the data arrays, saved as `.npy` files.
- **scikit-learn** (Pedregosa et al., 2011) for the Gaussian process regressor.

scikit-learn was chosen because it is simple, well documented and easy to follow line by line, and with 15 to 45 points per function nothing heavier is needed.

Alternatives considered:

- **PyTorch with GPyTorch, or BoTorch** (Balandat et al., 2020): custom kernels, batch queries and proper optimisation of the acquisition function. More power than this problem needs, at the cost of more complexity.
- **Neural networks (PyTorch, TensorFlow):** would overfit at this data size and do not give calibrated uncertainty without extra machinery.

## Kernel tuning (round 7)

`src/tune_kernels.py` compares five kernel setups for each function: RBF, RBF with ARD, Matern 1.5, Matern 2.5 and Matern 2.5 with ARD. ARD (Automatic Relevance Determination) gives each input its own length-scale. For each setup the script uses leave-one-out cross-validation: hide each point in turn, predict it from the rest, and measure the error. The score is that error divided by the spread of the outputs, so below 1 means better than guessing the average.

Results with 16 points per function (21 for Function 3, 36 for Function 4, 26 for Functions 5 and 6, 36 for Function 7, 46 for Function 8):

| Function | RBF | Best kernel | Best score |
|---|---|---|---|
| 1 | 1.13 | Matern 1.5 | 1.11 |
| 2 | 1.00 | Matern 2.5 with ARD | 0.66 |
| 3 | 1.08 | Matern 1.5 | 1.07 |
| 4 | 0.26 | RBF (all equal) | 0.26 |
| 5 | 0.16 | Matern 2.5 | 0.14 |
| 6 | 0.68 | Matern 1.5 | 0.61 |
| 7 | 0.53 | Matern 2.5 | 0.53 |
| 8 | 0.31 | Matern 2.5 with ARD | 0.18 |

What this showed:

- Matern kernels were equal to or better than RBF for most functions, in line with the advice in Snoek et al. (2012).
- ARD helped clearly only for Functions 2 and 8, so it is switched on only there. In an earlier test on the 15-point data, ARD fitted unstably in other functions, with settings hitting their limits.
- For Functions 1 and 3, no kernel predicted hidden points better than guessing the average, so queries for those two are low confidence.
- The best kernel per function stayed the same when one more point was added, except Function 4, where the kernels were within noise of each other.

The chosen kernels are in `KERNEL_BY_FUNCTION` in `src/compute_all_queries.py`.

## Limitations

- **Kernel.** Chosen on 16 to 46 points, so the cross-validation scores are noisy and small differences should not be trusted. Revisit as the datasets grow.
- **Beta.** Srinivas et al. give a formula for how beta should grow over time. I use a fixed value per function, chosen by hand.
- **Candidate search.** Random sampling in 4D and above is crude compared with optimising the acquisition function directly.
- **Function 1.** Its outputs are almost all near zero, which gives the model very little to learn from. Rescaling or transforming the outputs is a possible next step, and is not implemented.
- **Single model.** Each function uses one GP, with no ensemble.

## Next steps

1. Re-run `src/tune_kernels.py` each round and check the chosen kernels are stable.
2. Try random search or Hyperband for the tuning if the grid becomes too slow.
3. Read about trust-region methods designed for higher dimensions, such as TuRBO (Eriksson et al., 2019), for Functions 6 to 8.
4. Look at BoTorch to see how much a proper acquisition optimiser would change the picks.

## References

- Balandat, M. et al. (2020). BoTorch: A Framework for Efficient Monte-Carlo Bayesian Optimization. NeurIPS.
- Brochu, E., Cora, V. M. and de Freitas, N. (2010). A Tutorial on Bayesian Optimization of Expensive Cost Functions. https://arxiv.org/abs/1012.2599
- Eriksson, D. et al. (2019). Scalable Global Optimization via Local Bayesian Optimization. NeurIPS.
- Frazier, P. I. (2018). A Tutorial on Bayesian Optimization. https://arxiv.org/abs/1807.02811
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR.
- Rasmussen, C. E. and Williams, C. K. I. (2006). Gaussian Processes for Machine Learning. MIT Press.
- Shahriari, B. et al. (2016). Taking the Human Out of the Loop: A Review of Bayesian Optimization. Proceedings of the IEEE.
- Snoek, J., Larochelle, H. and Adams, R. P. (2012). Practical Bayesian Optimization of Machine Learning Algorithms. NeurIPS.
- Srinivas, N., Krause, A., Kakade, S. and Seeger, M. (2010). Gaussian Process Optimization in the Bandit Setting. ICML.
