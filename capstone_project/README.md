# Black-Box Optimisation Capstone

Imperial College Business School, Executive Programme in Machine Learning and AI.

## Overview

This repo holds my work on the Black-Box Optimisation (BBO) challenge: finding the maximum of eight unknown functions of increasing dimensionality (2D to 8D) without ever seeing their equations. Each week I submit one new query point per function to a course portal. The portal evaluates the hidden function at that point and sends back the result, which I add to my dataset and use to choose the next query.

The aim is to find good inputs efficiently, with a limited budget of evaluations. This mirrors real problems where every evaluation is expensive, such as tuning model hyperparameters or calibrating a pricing model.

## The eight functions

| Function | Dimensions | What it represents |
|---|---|---|
| 1 | 2D | Detecting a contamination source from proximity readings (outputs are mostly near 0) |
| 2 | 2D | Maximising a noisy log-likelihood score |
| 3 | 3D | Minimising side effects across three drug compounds (framed as maximisation) |
| 4 | 4D | Warehouse placement optimisation |
| 5 | 4D | Maximising yield in a unimodal chemical process |
| 6 | 5D | Optimising a cake recipe across five ingredients |
| 7 | 6D | Tuning six ML hyperparameters |
| 8 | 8D | Tuning eight ML hyperparameters |

## Inputs and outputs

- **Input:** for each function, a query `x1-x2-...-xn`. Every value is between 0 and 1, written to six decimal places, and `n` matches the function's dimensionality. Example for a 2D function: `0.414141-0.040404`.
- **Output:** a single score returned by the portal. The goal is to maximise it.
- **Storage:** each function has an inputs array (`n_points x n_dims`) and an outputs array (`n_points`) saved as `.npy` files. Row `i` of the inputs matches element `i` of the outputs.

Each function started with a baseline set of points that scales with its dimensionality (10, 10, 15, 30, 20, 20, 30 and 40 points). One point per function is added each week. After seven rounds the counts are 17, 17, 22, 37, 27, 27, 37 and 47.

## Approach

1. **Surrogate model.** For each function I fit a Gaussian Process (`scikit-learn`'s `GaussianProcessRegressor`) with an RBF kernel plus a white-noise term. It gives a predicted value and an uncertainty at any candidate point.
2. **Acquisition function.** Candidates are scored with Upper Confidence Bound: `UCB(x) = mean(x) + beta * std(x)`. A higher beta favours exploring uncertain regions, and a lower beta favours exploiting areas already predicted to score well.
3. **Candidate search.** For 2D and 3D, I search a dense grid. For 4D and above, a grid is too large (the curse of dimensionality), so I score 50,000 random points instead.
4. **Repeat-query guard.** Candidates within 0.02 of any previously evaluated point are ignored. Without this, the model kept re-picking my best-known points, which wastes a query.
5. **Per-function beta.** Exploration is eased for the lower-dimensional functions, where the data covers the space better, and kept high for the sparsely covered higher-dimensional ones:

   | Function | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
   |---|---|---|---|---|---|---|---|---|
   | beta | 2.0 | 2.0 | 2.5 | 3.0 | 3.0 | 3.5 | 3.5 | 4.0 |

### How the strategy has changed

- **Round 1:** neutral UCB (beta around 2), with no prior signal.
- **Round 2:** much more exploration, since the data was too sparse to trust the model.
- **Round 3:** a separate beta per function, as in the table above.
- **Rounds 4 and 5:** the same settings. In round 5 I added the repeat-query guard.
- **Rounds 6 and 7:** I added `src/tune_kernels.py`, which compares kernels by leave-one-out cross-validation, and from round 7 each function uses its own kernel (Matern with per-input length-scales for Functions 2 and 8). Betas stayed the same.
- **Round 8:** same kernels and betas, now with the round 7 results added. Function 2's query is a far corner with no data, so it is an exploration gamble.

For the sources behind each design choice, the libraries considered, an ARD experiment and the known limitations, see [docs/technical_justification.md](docs/technical_justification.md).

## Repository structure

```
capstone_project/
├── data/
│   ├── function_1 ... function_8/   # inputs and outputs .npy files
│   └── weekly_emails/               # raw inputs/outputs text from each week's email
├── src/
│   ├── append_weekly_data.py        # adds each week's new results to the .npy files
│   ├── compute_all_queries.py       # fits the GPs and proposes the next 8 queries
│   ├── tune_kernels.py              # compares kernels per function with leave-one-out cross-validation
│   └── dedupe_function_data.py      # one-off cleanup for accidental duplicate rows
├── notebooks/                       # early experiments and scratch work
├── results/queries_log.md           # queries submitted and the scores returned
├── docs/reflections.md              # discussion board reflections
├── docs/technical_justification.md  # sources and reasoning for each design choice
├── requirements.txt
└── README.md
```

## How to reproduce

```bash
pip install -r requirements.txt
```

Each week:

1. Add the new week's inputs and outputs from the email to the `weeks` dictionary in `src/append_weekly_data.py`.
2. Run `python src/append_weekly_data.py`. It skips any row already in the data, so it is safe to re-run.
3. Run `python src/compute_all_queries.py`. It prints the 8 query strings.
4. Submit the strings on the portal.

## Libraries

- **NumPy** for the data arrays.
- **scikit-learn** for the Gaussian Process models.

I chose a Gaussian Process because, with 17 to 47 points per function, I need both a prediction and an honest uncertainty estimate. A neural network would overfit on this little data and would not give calibrated uncertainty without extra machinery. The trade-off is flexibility: libraries such as PyTorch with BoTorch would allow custom kernels and proper acquisition optimisation, but scikit-learn is simpler and easier to explain.

## Limitations and next steps

- **Sparse high dimensions.** Functions 6 to 8 are still thinly covered relative to their size, and the random candidate search is crude compared with properly optimising the acquisition function.
- **Function 1.** Its outputs are almost all near 0, which gives the model very little to learn from. Rescaling the outputs, or modelling their logarithm, is a next step.
- **Single model.** Each function uses one Gaussian Process. Averaging several models would make the proposals more stable.
- **Length-scales.** I haven't yet inspected the fitted per-dimension length-scales to see which inputs matter least.