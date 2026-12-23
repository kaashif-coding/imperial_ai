# Technical justification

This document explains why the BBO strategy in this repo is built the way it is, which sources each choice comes from, and where it falls short. Where a choice is my own judgement and not taken from a paper, it says so.

## Summary

The strategy is Bayesian optimisation: fit a Gaussian process (GP) to the points evaluated so far, then pick the next query with an Upper Confidence Bound (UCB) rule. It suits the problem because each function allows only one query a week and each has 15 to 45 points. At that size a GP gives both a prediction and an honest uncertainty estimate at every candidate point, and UCB turns those two numbers into a decision.

## Design choices and their sources

| Choice in the code | Why | Source | Status |
|---|---|---|---|
| Gaussian process surrogate (`GaussianProcessRegressor`) | Works with very little data and gives uncertainty, which a point-estimate model cannot | Rasmussen and Williams, *Gaussian Processes for Machine Learning* (2006) | From the literature |
| RBF kernel plus white noise | RBF encodes smoothness; the noise term handles noisy outputs | Same book; Snoek, Larochelle and Adams (2012) | RBF is a simplification; Snoek et al. recommend Matern (see limitations) |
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

## Experiment: ARD (per-input length-scales)

Automatic Relevance Determination gives each input its own length-scale, so the GP can learn that some inputs matter more than others. It is a switch in `src/compute_all_queries.py` (`USE_ARD`) and is **off** for rounds 1 to 6, so the submitted queries can be reproduced.

I ran it on the data after round 5 as a test, without submitting anything. What I saw:

- The fitted length-scales differ a lot between inputs. For Function 1 the first input's length-scale went to the upper bound (10) while the second was very short (0.014), which would mean the output depends mostly on the second input.
- In Function 8, the sixth and eighth inputs hit the upper bound, which may mean they matter little, but with 45 points in 8 dimensions I would not trust that yet.
- Several fits hit their bounds, including the noise term for Functions 1 to 3, which is a sign the model is under-determined at this data size.
- The proposed queries changed substantially for most functions (Functions 2 and 3 moved to the corners of the space).

Conclusion: ARD is worth continuing to watch, mainly for the 6D and 8D functions, but the results are not reliable enough yet to switch it on. I will revisit it as the datasets grow.

## Limitations

- **Kernel.** RBF assumes a very smooth function. Function 4 showed a sharp spike (+0.60 in round 4, back to -0.05 in round 5), which suggests a Matern kernel may fit better. Not yet tested.
- **Beta.** Srinivas et al. give a formula for how beta should grow over time. I use a fixed value per function, chosen by hand.
- **Candidate search.** Random sampling in 4D and above is crude compared with optimising the acquisition function directly.
- **Function 1.** Its outputs are almost all near zero, which gives the model very little to learn from. Rescaling or transforming the outputs is a possible next step, and is not implemented.
- **Single model.** Each function uses one GP, with no ensemble.

## Next steps

1. Test a Matern kernel against RBF.
2. Revisit ARD as the datasets grow.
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
