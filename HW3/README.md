# Homework 3

Code and results for STAT 37711 Homework 3. `run_hw3.py` runs the coding parts (Problem 2(c) and Problem 3) and saves the metrics, grid search results, and plots to `results/`. The write-up for all problems, including the derivations for Problems 1 and 2(a)–(b), is in `results/solution.md`.

## Run it

From this folder:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run_hw3.py
```

The full run takes a few minutes, most of it in the two grid searches.

## Data

- `data/winequality-white.csv`: the white wine file from the UCI wine quality dataset (semicolon separated, `quality` is the last column). The script makes a seeded 70/10/20 train/validation/test split.
- `data/dset0.csv`, `data/dset1.csv`: the provided boosting datasets (no header, label in the first column).

Everything uses seed 42, so the splits and results are reproducible.
