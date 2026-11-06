# Homework 2

Code and results for STAT 37711 Homework 2. `run_hw2.py` runs all three problems on the provided data and saves the metrics, plots, and Problem 3 test predictions to `results/`. The write-up is in `results/solution.md`.

## Run it

From this folder:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run_hw2.py
```

The first two problems use seeded 80/10/10 train, validation, and test splits. Problem 3 uses the provided splits. The script uses seed 42 so the splits and model runs are reproducible.

The retail model uses `log1p(Quantity)` because the quantity values have a long right tail. The RKS and MLP CSVs each contain one headerless prediction per row of the provided `test.csv`.

`starter/` contains the helper files that came with the assignment. The main script has its own model implementations.
