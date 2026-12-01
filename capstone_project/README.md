# Capstone Project

Data, notebooks, and scripts for the Bayesian optimisation capstone challenge.

## Layout

- `data/function_1` through `data/function_8`: `.npy` inputs and outputs
- `data/weekly_emails`: raw weekly email inputs and outputs
- `src`: data-management and query-generation scripts
- `notebooks`: analysis notebooks
- `results`: submitted-query records
- `docs`: reflections and discussion notes

## Usage

Add weekly observations by updating `src/append_weekly_data.py`, then run:

```bash
python src/append_weekly_data.py
python src/compute_all_queries.py
```
