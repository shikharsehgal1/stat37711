"""STAT 37711 Homework 3: code for problems 2(c) and 3.
Run with: python run_hw3.py
Data files are expected in data/, outputs are written to results/.
"""
from itertools import product
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import mean_squared_error, accuracy_score, log_loss

SEED = 42
path = Path(__file__).resolve().parent
data_dir = path / 'data'
out_dir = path / 'results'
out_dir.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Problem 2(c): train / validation / test split and grid search on wine data
# ---------------------------------------------------------------------------
wine = pd.read_csv(data_dir / 'winequality-white.csv', sep=';')
X = wine.drop(columns='quality').to_numpy(dtype=float)
y = wine['quality'].to_numpy(dtype=float)

# 70 / 10 / 20 split: first take off the 20% test set, then 1/8 of the
# remaining 80% is the 10% validation set.
X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.125, random_state=SEED)
print(f'Wine: {len(y_train)} train, {len(y_val)} validation, {len(y_test)} test')

# KNN is distance based, so standardize with the training statistics.
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

knn_grid = {
    'n_neighbors': list(range(1, 63)),
    'weights': ['uniform', 'distance'],
    'p': [1, 1.5, 2, 3],
}
rf_grid = {
    'n_estimators': [50, 150],
    'max_depth': [None, 5, 10, 15, 20, 30],
    'min_samples_leaf': [1, 2, 4, 8],
    'max_features': [0.2, 0.33, 0.5, 0.67, 0.85, 1.0],
    'min_samples_split': [2, 10],
}


def all_params(grid):
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in product(*grid.values())]


def grid_search(make_model, grid, Xtr, Xva, Xte):
    """Fit on train for every parameter set, pick the best by validation MSE."""
    param_list = all_params(grid)
    rows = []
    for params in param_list:
        model = make_model(params).fit(Xtr, y_train)
        rows.append({**params, 'val_mse': mean_squared_error(y_val, model.predict(Xva)),
                     'test_mse': mean_squared_error(y_test, model.predict(Xte))})
    rows = pd.DataFrame(rows)
    best_idx = int(rows['val_mse'].idxmin())
    return rows, param_list[best_idx], rows.loc[best_idx]


models = {
    'KNeighborsRegressor': (lambda p: KNeighborsRegressor(**p), knn_grid, X_train_s, X_val_s, X_test_s),
    'RandomForestRegressor': (lambda p: RandomForestRegressor(**p, random_state=SEED, n_jobs=-1),
                              rf_grid, X_train, X_val, X_test),
}

p2_results = {'n_train': len(y_train), 'n_val': len(y_val), 'n_test': len(y_test),
              'baseline_test_mse': mean_squared_error(y_test, np.full_like(y_test, y_train.mean()))}
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (name, (make_model, grid, Xtr, Xva, Xte)) in zip(axes, models.items()):
    start = time.time()
    rows, best_params, best = grid_search(make_model, grid, Xtr, Xva, Xte)
    rows.to_csv(out_dir / f'problem2_{name}_grid.csv', index=False)
    print(f'P2 {name}: {len(rows)} parameter sets ({time.time() - start:.0f}s)')
    print(f'   best params {best_params}')
    print(f'   validation MSE {best.val_mse:.4f}, test MSE {best.test_mse:.4f}')

    # how the validation score of the chosen model compares to the rest of the grid
    corr = np.corrcoef(rows['val_mse'], rows['test_mse'])[0, 1]
    test_rank = int((rows['test_mse'] < best.test_mse).sum()) + 1
    p2_results[name] = {
        'n_param_sets': len(rows),
        'best_params': best_params,
        'best_val_mse': best.val_mse,
        'best_test_mse': best.test_mse,
        'gap_test_minus_val': best.test_mse - best.val_mse,
        'oracle_test_mse': rows['test_mse'].min(),
        'rank_of_selected_by_test_mse': test_rank,
        'corr_val_test_over_grid': corr,
    }

    ax.scatter(rows['val_mse'], rows['test_mse'], s=6, alpha=0.5)
    ax.scatter([best.val_mse], [best.test_mse], color='red', s=30, label='selected')
    lo = min(rows['val_mse'].min(), rows['test_mse'].min())
    hi = max(rows['val_mse'].max(), rows['test_mse'].max())
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
    ax.set_xlabel('validation MSE')
    ax.set_ylabel('test MSE')
    ax.set_title(name)
    ax.legend()
fig.tight_layout()
fig.savefig(out_dir / 'problem2_val_vs_test.png', dpi=200)
plt.close(fig)

with open(out_dir / 'problem2_metrics.json', 'w') as f:
    json.dump(p2_results, f, indent=2)


# ---------------------------------------------------------------------------
# Problem 3: gradient boosting with more and more trees on dset0 and dset1
# ---------------------------------------------------------------------------
n_trees = [1, 10, 100, 300, 1000]
p3_results = {}
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, name in zip(axes, ['dset0', 'dset1']):
    df = pd.read_csv(data_dir / f'{name}.csv', header=None)
    Xd = df.iloc[:, 1:].to_numpy(dtype=float)
    yd = df.iloc[:, 0].to_numpy(dtype=int)
    Xtr, Xte, ytr, yte = train_test_split(Xd, yd, test_size=0.3, random_state=SEED, stratify=yd)

    # 5-fold CV accuracy on the full data as a less noisy check (test set is only 150 points)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for m in n_trees:
        gb = GradientBoostingClassifier(n_estimators=m, random_state=SEED).fit(Xtr, ytr)
        cv_acc = cross_val_score(GradientBoostingClassifier(n_estimators=m, random_state=SEED),
                                 Xd, yd, cv=cv, n_jobs=-1).mean()
        rows.append({
            'n_trees': m,
            'train_acc': accuracy_score(ytr, gb.predict(Xtr)),
            'test_acc': accuracy_score(yte, gb.predict(Xte)),
            'train_logloss': log_loss(ytr, gb.predict_proba(Xtr)),
            'test_logloss': log_loss(yte, gb.predict_proba(Xte)),
            'cv_acc': cv_acc,
        })
    rows = pd.DataFrame(rows)

    # linear baseline, to see how much of the signal is nonlinear
    logit = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    logit_test = accuracy_score(yte, logit.predict(Xte))
    logit_cv = cross_val_score(LogisticRegression(max_iter=1000), Xd, yd, cv=cv).mean()

    print(f'\nP3 {name} (class balance {yd.mean():.3f}):')
    print(rows.to_string(index=False, float_format='%.4f'))
    print(f'   logistic regression: test acc {logit_test:.4f}, 5-fold CV acc {logit_cv:.4f}')
    p3_results[name] = {'boosting': rows.to_dict(orient='records'),
                        'logistic_test_acc': logit_test, 'logistic_cv_acc': logit_cv}

    # finer curve for the plot, using staged predictions from one 1000-tree fit
    gb = GradientBoostingClassifier(n_estimators=1000, random_state=SEED).fit(Xtr, ytr)
    train_err = [1 - accuracy_score(ytr, p) for p in gb.staged_predict(Xtr)]
    test_err = [1 - accuracy_score(yte, p) for p in gb.staged_predict(Xte)]
    ax.plot(range(1, 1001), train_err, label='train')
    ax.plot(range(1, 1001), test_err, label='test')
    ax.set_xscale('log')
    ax.set_xlabel('number of trees')
    ax.set_ylabel('misclassification error')
    ax.set_title(name)
    ax.legend()
fig.tight_layout()
fig.savefig(out_dir / 'problem3_error_vs_trees.png', dpi=200)
plt.close(fig)

with open(out_dir / 'problem3_metrics.json', 'w') as f:
    json.dump(p3_results, f, indent=2)
