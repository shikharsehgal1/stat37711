"""STAT 37711 Homework 4: coding parts of Problems 2 and 3.

Run from this folder with: python run_hw4.py
Writes results/problem2_metrics.json and results/problem3_metrics.json.
Set HW4_BOOT (default 1000) to change the number of bootstrap replicates.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

RANDOM_SEED = 42
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
N_BOOT = int(os.environ.get("HW4_BOOT", 1000))


# ---------------------------------------------------------------------------
# Problem 2: ATT on the LaLonde (NSW treated + PSID controls) data
# ---------------------------------------------------------------------------
# Data, nuisance models and cross-fitting follow the course notebook
# vveitch/causality-tutorials/ATE_Estimation_with_Machine_Learning.ipynb.

def load_lalonde():
    cols = ['treatment', 'age', 'education', 'black', 'hispanic', 'married',
            'nodegree', 'RE74', 'RE75', 'RE78']
    read = lambda f: pd.read_csv(DATA / f, header=None, sep=r"\s\s",
                                 names=cols, engine='python')
    df = pd.concat([read('psid_controls.txt'), read('nswre74_treated.txt')])
    df = df.reset_index(drop=True).drop(columns=['nodegree'])
    df['pos74'] = (df['RE74'] > 0).astype(int)
    df['pos75'] = (df['RE75'] > 0).astype(int)
    df['treatment'] = df['treatment'].astype(int)
    return df


def make_Q_model(n_jobs=-1):
    # same outcome model as the notebook
    return RandomForestRegressor(random_state=RANDOM_SEED, n_estimators=500,
                                 max_depth=None, n_jobs=n_jobs)


def make_g_model():
    # same propensity model as the notebook (only needed for its AIPTW estimate)
    return RandomForestClassifier(n_estimators=100, max_depth=5,
                                  random_state=RANDOM_SEED)


def crossfit_Q(X, y, A, n_splits=10, groups=None, n_jobs=-1, seed=RANDOM_SEED):
    """K-fold cross-fitting of Q(a, x) = E[Y | A=a, X=x].

    Returns out-of-fold predictions Q0 = Q(0, x_i) and Q1 = Q(1, x_i).
    If `groups` is given (bootstrap copies of the same original row), all
    copies of a row are kept in the same fold so a row never predicts itself.
    """
    XA = X.copy()
    XA['A'] = A
    X0, X1 = XA.assign(A=0), XA.assign(A=1)
    Q0, Q1 = np.full(len(y), np.nan), np.full(len(y), np.nan)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    if groups is None:
        splits = kf.split(XA)
    else:
        uniq = np.unique(groups)
        splits = []
        for _, test_g in kf.split(uniq):
            test = np.isin(groups, uniq[test_g])
            splits.append((np.where(~test)[0], np.where(test)[0]))
    for tr, te in splits:
        q = make_Q_model(n_jobs)
        q.fit(XA.iloc[tr], y[tr])
        Q0[te] = q.predict(X0.iloc[te])
        Q1[te] = q.predict(X1.iloc[te])
    return Q0, Q1


def att_plugin(Q0, Q1, A):
    """Plug-in ATT: average of Q(1,x) - Q(0,x) over the treated units."""
    t = A == 1
    return float(np.mean(Q1[t] - Q0[t]))


def att_plugin_obs(Q0, Y, A):
    """Variant that uses the observed Y for the treated: mean(Y - Q(0,x)) over treated."""
    t = A == 1
    return float(np.mean(Y[t] - Q0[t]))


def att_aiptw(Q0, g, A, Y):
    """The notebook's double ML ATT estimator, for comparison."""
    p = A.mean()
    tau = np.mean(A * (Y - Q0) - (1 - A) * (g / (1 - g)) * (Y - Q0)) / p
    scores = (A * (Y - Q0) - (1 - A) * (g / (1 - g)) * (Y - Q0) - tau * A) / p
    return float(tau), float(np.std(scores) / np.sqrt(len(Y)))


def one_bootstrap(b, X, Y, A):
    rng = np.random.default_rng(RANDOM_SEED + 1 + b)
    # resample within treated and control so every replicate has both groups
    idx = np.concatenate([rng.choice(np.where(A == a)[0], (A == a).sum())
                          for a in (0, 1)])
    Xb = X.iloc[idx].reset_index(drop=True)
    Q0, Q1 = crossfit_Q(Xb, Y[idx], A[idx], groups=idx, n_jobs=1,
                        seed=RANDOM_SEED + b)
    return att_plugin(Q0, Q1, A[idx]), att_plugin_obs(Q0, Y[idx], A[idx])


def problem2():
    df = load_lalonde()
    X = df.drop(columns=['RE78', 'treatment'])
    Y = df['RE78'].to_numpy(float)
    A = df['treatment'].to_numpy(int)
    print(f"LaLonde: n={len(df)}, treated={A.sum()}, control={(A == 0).sum()}")

    Q0, Q1 = crossfit_Q(X, Y, A)
    tau = att_plugin(Q0, Q1, A)
    tau_obs = att_plugin_obs(Q0, Y, A)
    print(f"Plug-in ATT  mean_treated[Q1-Q0]   = {tau:9.1f}")
    print(f"Plug-in ATT  mean_treated[Y-Q0]    = {tau_obs:9.1f}")

    # notebook's AIPTW (cross-fitted propensity score) for comparison
    g = np.full(len(Y), np.nan)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
    for tr, te in skf.split(X, A):
        gm = make_g_model().fit(X.iloc[tr], A[tr])
        g[te] = gm.predict_proba(X.iloc[te])[:, 1]
    aiptw, aiptw_se = att_aiptw(Q0, g, A, Y)
    keep = g < 0.9
    aiptw_ov, aiptw_ov_se = att_aiptw(Q0[keep], g[keep], A[keep], Y[keep])
    print(f"AIPTW ATT (notebook)              = {aiptw:9.1f} +- {1.96 * aiptw_se:.1f}")
    print(f"AIPTW ATT, g<0.9 (notebook)       = {aiptw_ov:9.1f} +- {1.96 * aiptw_ov_se:.1f}")

    # naive difference in means, for context
    naive = float(Y[A == 1].mean() - Y[A == 0].mean())

    print(f"Bootstrapping ({N_BOOT} replicates, refitting the cross-fitted Q each time)...")
    boots = Parallel(n_jobs=-1)(delayed(one_bootstrap)(b, X, Y, A)
                                for b in range(N_BOOT))
    boots = np.array(boots)

    def ci(est, draws):
        lo, hi = np.percentile(draws, [2.5, 97.5])
        se = draws.std(ddof=1)
        return {"estimate": est, "boot_se": float(se),
                "percentile_ci": [float(lo), float(hi)],
                "normal_ci": [est - 1.96 * se, est + 1.96 * se],
                "basic_ci": [float(2 * est - hi), float(2 * est - lo)]}

    out = {
        "n": int(len(Y)), "n_treated": int(A.sum()),
        "naive_diff_in_means": naive,
        "plugin_Q1_minus_Q0": ci(tau, boots[:, 0]),
        "plugin_Y_minus_Q0": ci(tau_obs, boots[:, 1]),
        "notebook_aiptw": {"estimate": aiptw, "se": aiptw_se,
                           "ci": [aiptw - 1.96 * aiptw_se, aiptw + 1.96 * aiptw_se]},
        "notebook_aiptw_overlap_g_lt_0.9": {
            "estimate": aiptw_ov, "se": aiptw_ov_se,
            "ci": [aiptw_ov - 1.96 * aiptw_ov_se, aiptw_ov + 1.96 * aiptw_ov_se]},
        "n_boot": N_BOOT,
    }
    for k in ("plugin_Q1_minus_Q0", "plugin_Y_minus_Q0"):
        r = out[k]
        print(f"{k}: {r['estimate']:.1f}, boot SE {r['boot_se']:.1f}, "
              f"95% percentile CI [{r['percentile_ci'][0]:.1f}, {r['percentile_ci'][1]:.1f}]")
    (RESULTS / "problem2_metrics.json").write_text(json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------------------
# Problem 3: fairness on the modified Adult data
# ---------------------------------------------------------------------------

def fairness_stats(p, y, z):
    """DP, EO, PP from the assignment, with p = sigma(f_hat(x)) the predicted probability."""
    z, y = z.astype(bool), y.astype(int)
    dp = p[z].mean() - p[~z].mean()
    eo = p[z & (y == 1)].mean() - p[~z & (y == 1)].mean()
    res = np.abs(y - p)
    pp = res[z].mean() - res[~z].mean()
    return {"DP": float(dp), "EO": float(eo), "PP": float(pp)}


def make_gb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                          random_state=RANDOM_SEED)


def run_fairness(df, sens, drop):
    """(b) FTU classifier without `sens`, (c) classifier with `sens` marginalized out."""
    y = df['income'].to_numpy(int)
    z = df[sens].astype(int).to_numpy()
    X = df.drop(columns=['income', sens] + drop)
    Xtr, Xte, ytr, yte, ztr, zte = train_test_split(
        X, y, z, test_size=0.2, random_state=RANDOM_SEED, stratify=y)

    # (b) fairness through unawareness
    ftu = make_gb().fit(Xtr, ytr)
    p_ftu = ftu.predict_proba(Xte)[:, 1]

    # (c) fit f(x, z), then average over z in {0, 1} with equal weights
    Xztr = Xtr.assign(**{sens: ztr})
    full = make_gb().fit(Xztr, ytr)
    p_by_z = [full.predict_proba(Xte.assign(**{sens: v}))[:, 1] for v in (0, 1)]
    p_inv = np.mean(p_by_z, axis=0)
    p_full = full.predict_proba(Xte.assign(**{sens: zte}))[:, 1]

    def summary(p):
        return {"accuracy": float(np.mean((p >= 0.5) == yte)),
                "mean_pred_z1": float(p[zte == 1].mean()),
                "mean_pred_z0": float(p[zte == 0].mean()),
                **fairness_stats(p, yte, zte)}

    out = {"sensitive": sens,
           "test_base_rate_z1": float(yte[zte == 1].mean()),
           "test_base_rate_z0": float(yte[zte == 0].mean()),
           "FTU": summary(p_ftu),
           "f_inv": summary(p_inv),
           "f_with_z (reference)": summary(p_full)}
    print(f"\nSensitive attribute: {sens} (also dropped: {drop or 'nothing'})")
    print(f"  test P(Y=1|{sens}=1)={out['test_base_rate_z1']:.3f}, "
          f"P(Y=1|{sens}=0)={out['test_base_rate_z0']:.3f}")
    for name in ("FTU", "f_inv", "f_with_z (reference)"):
        r = out[name]
        print(f"  {name:22s} acc={r['accuracy']:.4f}  DP={r['DP']:+.4f}  "
              f"EO={r['EO']:+.4f}  PP={r['PP']:+.4f}")
    return out


def problem3():
    df = pd.read_csv(DATA / "fairness_data.csv")
    df['sex'] = df['sex'].astype(int)
    # how Z enters the data: which features does it move?
    corr = df.astype(float).corr()['Z'].drop(['Z', 'income'])
    top = corr.abs().sort_values(ascending=False).head(6)
    print("Features most correlated with Z:", {k: round(corr[k], 3) for k in top.index})
    out = {"features_most_correlated_with_Z": {k: float(corr[k]) for k in top.index},
           "synthetic_Z": run_fairness(df, 'Z', drop=[]),
           "sex": run_fairness(df, 'sex', drop=['Z'])}
    (RESULTS / "problem3_metrics.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    print("=== Problem 3 ===")
    problem3()
    print("\n=== Problem 2 ===")
    problem2()
