# Reflections

## Module 16: Repository structure, libraries and documentation

**Repository structure**

The repo started as a flat folder: one `initial_data` folder with a subfolder per function (function_1 to function_8), each holding an inputs and an outputs .npy file, plus a handful of scripts and notebooks sitting next to it. It worked, but it wasn't easy for someone landing on it cold to find their way around.

I've now split it up. `data` holds the .npy files and the raw weekly emails, `src` holds the three scripts (append the weekly results, propose the next 8 queries, and a one-off duplicate cleanup), `notebooks` holds the early experiments, and `results` has a log of every query I've submitted and what it scored. That log matters more than I expected, because it's the only record of why I queried what I queried. I also added a requirements file and a .gitignore, and fixed the scripts so they find the data from their own location, whatever folder I run them from.

**Libraries and packages**

The core of my approach is NumPy and scikit-learn, specifically `GaussianProcessRegressor` with an RBF plus white noise kernel. With only 14 to 44 points per function, I need both a prediction and an uncertainty estimate for UCB, which a Gaussian process gives me directly. A neural network would overfit on this little data, and it wouldn't give honest uncertainty without extra machinery.

The trade-off is flexibility. PyTorch with something like BoTorch would allow custom kernels and proper acquisition optimisation, but scikit-learn is simple, readable and fast enough, and I'd rather understand every step. The other compromise is the candidate search. In 4D and above I score 50,000 random points instead of optimising the acquisition function properly, which is crude but cheap and easy to explain.

One practical fix this week: my script picked the exact same point again for two functions, because those were my best results so far and the model was already certain about them. I added a rule to ignore candidates too close to anything I've already queried. Small change, but it stopped me wasting a query.

**Documentation**

My README now covers the purpose, the input and output format, the eight functions, the approach and how the strategy changed round by round, the folder layout and how to reproduce a weekly run. It also lists the limitations, mainly that Function 1's outputs are almost all near zero, which gives the model very little to learn from, and that the higher-dimensional functions are still thinly covered. The next update will follow whatever I change in the strategy, so the documentation doesn't drift behind the code again.
