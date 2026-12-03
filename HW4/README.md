# Homework 4

Code and results for STAT 37711 Homework 4. `run_hw4.py` runs the coding parts (Problem 2(c)–(d) and Problem 3(b), (c), (e)) and saves the numbers to `results/`. The write-up for all problems, including the answers for Problem 1, Problem 2(a)–(b) and the proof in Problem 3(d), is in `results/solution.md`.

## Run it

From this folder:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run_hw4.py
```

The full run takes about 45–50 minutes on a 10-core laptop, almost all of it in the 1000-replicate bootstrap for Problem 2(d). Set `HW4_BOOT` to change the number of replicates (e.g. `HW4_BOOT=50` for a quicker run).

## Data

- `data/psid_controls.txt`, `data/nswre74_treated.txt`: the LaLonde data (NSW treated units and PSID controls) used in the course notebook [`ATE_Estimation_with_Machine_Learning.ipynb`](https://github.com/vveitch/causality-tutorials/blob/main/ATE_Estimation_with_Machine_Learning.ipynb), copied from the same source the notebook reads.
- `data/fairness_data.csv`: the provided modified Adult data, with the synthetic sensitive attribute `Z`.

Everything uses seed 42, so the splits and results are reproducible.
