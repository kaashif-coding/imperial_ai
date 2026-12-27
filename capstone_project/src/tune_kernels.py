"""
Compare Gaussian process kernel settings for each function using
leave-one-out cross-validation (LOO-CV).

For each point in turn: hide it, fit the GP on all the other points, predict
the hidden point, and record the error. The score is the LOO root-mean-square
error divided by the standard deviation of the outputs, so functions with very
different scales can be compared:
    score < 1  -> the model predicts hidden points better than just guessing the mean
    score >= 1 -> no better than guessing the mean

Lower is better. This is a read-only check: it does not change any data.
"""

import glob
import os
import warnings

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, "..", "data")


def find_file(folder, keyword):
    matches = [f for f in glob.glob(os.path.join(folder, "*.npy"))
               if keyword in os.path.basename(f).lower()]
    if not matches:
        raise FileNotFoundError(f"No '{keyword}' file in {folder}")
    return matches[0]


def make_kernel(name, n_dims):
    ls = [0.2] * n_dims if name.endswith("ARD") else 0.2
    bounds = (1e-2, 1e1)
    if name.startswith("RBF"):
        base = RBF(length_scale=ls, length_scale_bounds=bounds)
    elif name.startswith("Matern1.5"):
        base = Matern(length_scale=ls, length_scale_bounds=bounds, nu=1.5)
    else:
        base = Matern(length_scale=ls, length_scale_bounds=bounds, nu=2.5)
    return base + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-8, 1e-1))


CONFIGS = ["RBF", "RBF-ARD", "Matern1.5", "Matern2.5", "Matern2.5-ARD"]


def loo_score(X, Y, name):
    n, d = X.shape
    errs = []
    for i in range(n):
        mask = np.arange(n) != i
        gp = GaussianProcessRegressor(kernel=make_kernel(name, d), normalize_y=True,
                                      n_restarts_optimizer=1, random_state=0)
        gp.fit(X[mask], Y[mask])
        errs.append(gp.predict(X[i:i + 1])[0] - Y[i])
    return np.sqrt(np.mean(np.square(errs))) / (np.std(Y) + 1e-300)


print(f"{'Function':<10}{'n':>4}  " + "".join(f"{c:>15}" for c in CONFIGS) + "   best")
for f in range(1, 9):
    folder = os.path.join(BASE_DIR, f"function_{f}")
    X = np.load(find_file(folder, "input"))
    Y = np.load(find_file(folder, "output"))
    scores = [loo_score(X, Y, c) for c in CONFIGS]
    best = CONFIGS[int(np.argmin(scores))]
    print(f"{f:<10}{len(Y):>4}  " + "".join(f"{s:>15.3f}" for s in scores) + f"   {best}", flush=True)
