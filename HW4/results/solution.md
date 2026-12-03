# STAT 37711 — Homework 4

Numbers for the coding parts come from `run_hw4.py` (seed 42). The raw output is in `results/run_log.txt`, `results/problem2_metrics.json` and `results/problem3_metrics.json`.

## 1. Causal DAGs

### (a) Smoking and COVID-19 severity

The studies in the review mostly look at **hospitalized** patients. Being in the sample is then a collider:

```
Smoking ──► Hospitalized ◄── Severe COVID
```

Smokers are admitted more often for reasons other than COVID (COPD, heart disease, cancer, or a lower threshold for admitting someone with lung disease), and severe COVID also gets you admitted. Among people who are in the hospital, a non-smoker is more likely to be there *because* their COVID is severe, while a smoker may be there for one of the other reasons. Conditioning on hospitalization opens the path Smoking → Hospitalized ← Severity and produces a negative association even if smoking has no protective effect (or is harmful).

Other variables that can push in the same direction:

- **Confounding by age (and survival).** Age strongly increases COVID severity. In many populations older people smoke less, partly because many have quit and partly because heavy smokers die earlier (survivor bias). Age → Severity (+) and Age → Smoking (−) gives a negative Smoking–Severity association: `Smoking ◄── Age ──► Severity`. Comorbidities and socioeconomic status can act the same way.
- **Measurement error in smoking status.** Smoking status is self-reported or taken from records. Patients who are very sick (sedated, intubated) cannot be asked, so they are more often recorded as "non-smoker" or "unknown". Severity then causes the *recorded* smoking variable: `Severity ──► Recorded smoking ◄── True smoking`, which biases the association downward.

So the negative association does not mean smoking protects against severe COVID.

### (b) Berkeley admissions

This is Simpson's paradox, and the department applied to explains it:

```
Sex ──► Department ──► Admitted
 └──────────────────────► Admitted
```

Women applied disproportionately to departments that were very competitive (low admission rates for everyone, e.g. the humanities), while men applied more to departments with high admission rates (e.g. engineering and chemistry). Within each department women were admitted at a slightly *higher* rate, but because more of them applied where almost everyone is rejected, their aggregate rate is lower.

In DAG terms, the aggregate comparison measures the **total** effect of sex, which includes the path through department choice. The within-department comparison (conditioning on department) blocks that path and measures the **direct** effect of sex on the admissions decision, which is what a claim of discrimination *by the admissions committees* is about. That direct effect slightly favors women. (Whether the path through department choice is itself a problem, e.g. if departments popular with women are underfunded, is a separate question that this data can't answer.)

## 2. Average treatment effect on the treated

### (a) Why the ATT

Estimating \(\tau\) needs \(E[Y\mid A=1,X=x]\) **and** \(E[Y\mid A=0,X=x]\) for every \(x\) in the population. If some kinds of units (unmarried men over 55) almost never sign up, \(P(A=1\mid X=x)\approx0\) there, and we have almost no treated units to learn \(E[Y\mid A=1,X=x]\) from. The model has to extrapolate, and the estimate has high variance and depends on modeling choices (overlap/positivity fails).

\(\tau^{\text{ATT}}\) only averages over the covariate distribution of the **treated**. For a treated unit with covariates \(x\) we observe \(Y\) under treatment, and we only need \(E[Y\mid A=0,X=x]\) at the \(x\)'s that actually appear among the treated. That requires only \(P(A=1\mid X=x)<1\) (there are comparable controls), not \(P(A=1\mid X=x)>0\) everywhere. Units who are never treated simply drop out of the target. When untreated units are plentiful (as in the LaLonde data, with 2,490 PSID controls and 185 treated), this is a much easier problem.

It still answers a meaningful version of "the effect of the job training program": the effect **on the people who actually took part**, i.e. "did the program help its participants?". This is often the question that matters for evaluating an existing voluntary program. It is not the same as the ATE: if the effect is heterogeneous and people who sign up differ from those who don't (e.g. they expect to benefit more), the ATT does not tell you what would happen if you made the program mandatory or expanded it to new groups such as men over 55. For those policy questions the ATE (or the effect on the new target group) is what you want, and the data simply doesn't support estimating it well for groups that are never treated.

### (b) Plug-in estimator

Let \(\hat Q(a,x)\) be a fitted model of \(E[Y\mid A=a,X=x]\) (fit on all units with \(A\) as an input). The outer expectation in \(\tau^{\text{ATT}}\) is over \(X\mid A=1\), so replace it with the empirical average over the \(n_1\) treated units:
\[
\hat\tau^{\text{ATT}}=\frac{1}{n_1}\sum_{i:A_i=1}\big[\hat Q(1,x_i)-\hat Q(0,x_i)\big].
\]
This is the in-class plug-in estimator \(\frac1n\sum_i[\hat Q(1,x_i)-\hat Q(0,x_i)]\), restricted to the treated. Since for treated units \(E[Y\mid A=1,X=x_i]\) is the mean of their observed outcome, a natural variant replaces \(\hat Q(1,x_i)\) by \(Y_i\):
\[
\tilde\tau^{\text{ATT}}=\frac{1}{n_1}\sum_{i:A_i=1}\big[Y_i-\hat Q(0,x_i)\big].
\]
Both are consistent when \(\hat Q\) is. I use \(\hat\tau^{\text{ATT}}\) as the main estimator and report \(\tilde\tau^{\text{ATT}}\) alongside it. As in the notebook, \(\hat Q\) is cross-fitted (10 folds: each unit's predictions come from a forest that didn't see it); without this a fully grown random forest nearly interpolates the training data and \(\hat Q(1,x_i)\approx Y_i\) for the treated.

### (c) Estimate on the LaLonde data

Same data (185 NSW treated units, 2,490 PSID controls, \(n=2{,}675\)), same confounders and same outcome model as the notebook (`RandomForestRegressor(n_estimators=500, max_depth=None, random_state=42)`, cross-fitted over 10 folds).

| Estimator | ATT estimate (1978 earnings, $) |
|---|---|
| Naive difference in means, treated − control | −15,205 |
| **Plug-in, \(\hat\tau^{\text{ATT}}=\text{mean}_{A=1}[\hat Q(1,x)-\hat Q(0,x)]\)** | **1,087** |
| Plug-in variant, \(\tilde\tau^{\text{ATT}}=\text{mean}_{A=1}[Y-\hat Q(0,x)]\) | 485 |
| Notebook AIPTW (double ML), as published in the notebook | 1,301 ± 1,623 |
| Notebook AIPTW, re-run here with the same \(\hat Q\) | 1,172 ± 1,539 |
| Notebook AIPTW restricted to \(\hat g<0.9\), re-run here | 1,054 ± 1,668 |

(The notebook's propensity forest isn't seeded, so its AIPTW number moves a little from run to run.)

**Comparison.** The plug-in estimate, about **$1,090**, is close to the notebook's AIPTW estimate ($1,170–1,300). Both are far from the naive −$15,205, which is badly confounded: the PSID controls are much older, more often married and earned far more before the program than the NSW participants. Both are also in the range of the experimental benchmark for this program (about $1,800 from the NSW randomized trial), and well inside each other's uncertainty.

The two estimators differ in how they get there. The plug-in relies entirely on the outcome model: \(\hat Q(0,x)\) has to predict what treated units would have earned without the program, from controls that mostly look quite different from them. AIPTW starts from the same \(\hat Q(0,x)\) but adds a correction term, weighting control residuals by \(\hat g/(1-\hat g)\), so that errors in \(\hat Q\) are partly corrected using the propensity score. That makes it doubly robust and gives it a closed-form standard error. The plug-in has neither, so its bias is whatever bias \(\hat Q\) has in the region where the treated live.

The gap between the two plug-in versions (1,087 vs. 485) is a sign of that model error. They differ only in using \(\hat Q(1,x_i)\) or \(Y_i\) for the treated. The forest has only 185 treated units to learn \(Q(1,\cdot)\) from, and its out-of-fold predictions of treated earnings are on average about $600 too high (mean \(\hat Q(1,x_i)\) minus mean \(Y_i\) over the treated). So the plug-in answer is sensitive to how the outcome model is specified, which is the main reason to prefer the AIPTW estimator from the notebook.

### (d) Bootstrap confidence interval

**Procedure.** Nonparametric bootstrap with \(B=1000\) replicates. Each replicate:

1. Resamples the 185 treated and the 2,490 control units with replacement, separately, so every replicate has the original group sizes.
2. Refits the whole estimator: the 10-fold cross-fitted 500-tree forest \(\hat Q\), then \(\hat\tau^{\text{ATT}}\). Copies of the same original unit are kept in the same fold, so a unit is never used to predict itself.

The 95% interval is the 2.5th–97.5th percentile of the 1,000 bootstrap estimates.

| | Estimate | SE | 95% CI | Width |
|---|---|---|---|---|
| **Plug-in \(\hat\tau^{\text{ATT}}\), bootstrap percentile CI** | **1,087** | 729 (bootstrap) | **[−82, 2,768]** | 2,850 |
| Plug-in \(\hat\tau^{\text{ATT}}\), normal CI with bootstrap SE | 1,087 | 729 | [−341, 2,515] | 2,856 |
| Plug-in variant \(\tilde\tau^{\text{ATT}}\), bootstrap percentile CI | 485 | 809 | [−917, 2,149] | 3,066 |
| Notebook AIPTW (published) | 1,301 | 828 | [−322, 2,924] | 3,245 |
| Notebook AIPTW (re-run here) | 1,172 | 785 | [−367, 2,712] | 3,078 |

**Comparison.** The bootstrap interval for the plug-in estimator, **[−$82, $2,768]**, is very similar to the notebook's interval of about [−$320, $2,920]:

- It is slightly narrower (bootstrap SE 729 vs. 785–828 for AIPTW). That's expected, since the AIPTW correction term adds variance in exchange for reducing bias.
- Both intervals contain 0, so at the 95% level neither can rule out "no effect". Both also contain the experimental benchmark of about $1,800.

Two caveats make the plug-in interval less trustworthy than the width suggests:

- **The interval is skewed.** The bootstrap distribution sits to the right of the point estimate: the interval's midpoint is about $1,340 vs. the estimate of $1,087. This suggests that refitting the forest on resampled data moves the estimate systematically, i.e. the plug-in has bias that the interval doesn't fix. (The "basic" bootstrap interval, which reflects this shift, is [−$594, $2,256].)
- **The bootstrap assumes a well-behaved estimator.** The bootstrap is only guaranteed to work when the estimator is approximately normal and centered at the truth. A plug-in estimator built on a flexible ML model generally converges more slowly than \(\sqrt n\) and has first-order bias, so its bootstrap interval can be too narrow and badly centered. The AIPTW interval has a theoretical justification (the estimator is \(\sqrt n\)-consistent and asymptotically normal under the double ML conditions) that the plug-in interval lacks.

The two analyses agree on the substantive conclusion: a positive point estimate of roughly $1,000–1,300, with an uncertainty band too wide to exclude zero.

## 3. Fairness

Throughout, \(S=\sigma(\hat f(X))\in[0,1]\) is the classifier's predicted probability that \(Y=1\).

### (a) What the statistics measure

In the infinite-data limit the averages become conditional expectations:
\[
\text{DP}\to E[S\mid Z=1]-E[S\mid Z=0],\quad
\text{EO}\to E[S\mid Z=1,Y=1]-E[S\mid Z=0,Y=1],\quad
\text{PP}\to E[|Y-S|\mid Z=1]-E[|Y-S|\mid Z=0].
\]

- **DP — independence (demographic parity), \(S\perp Z\).** DP is 0 exactly when the average score is the same in both groups. If \(S\perp Z\) then DP = 0; the converse only holds for the mean, so DP = 0 is a necessary (first-moment) check of independence. For a hard classifier \(S\in\{0,1\}\) it is exactly demographic parity, \(P(\hat Y=1\mid Z=1)=P(\hat Y=1\mid Z=0)\).
- **EO — separation (equal opportunity), \(S\perp Z\mid Y\).** EO is 0 exactly when the average score among true positives is the same in both groups, i.e. equal (soft) true positive rates. Separation, \(S\perp Z\mid Y\), implies EO = 0. EO only looks at \(Y=1\); full equalized odds would also need the same for \(Y=0\) (equal false positive rates).
- **PP — sufficiency (predictive parity / calibration), \(Y\perp Z\mid S\).** Since \(Y\in\{0,1\}\), \(|Y-S|=Y(1-S)+(1-Y)S\) is the residual, and its mean is the error rate of the randomized classifier that predicts 1 with probability \(S\). If sufficiency holds, \(P(Y=1\mid S=s,Z=z)=r(s)\) does not depend on \(z\), so the residual's distribution given the score, \(E[|Y-S|\mid S=s,Z=z]=r(s)(1-s)+(1-r(s))s\), is the same in both groups. (If the score is also calibrated, \(r(s)=s\), this is \(2s(1-s)\).) PP compares the *marginal* mean residual, so it is 0 exactly when the two groups have the same expected (soft) error rate. It is 0 if the residual is independent of \(Z\), or if sufficiency holds and the two groups have the same score distribution (more precisely the same mean of \(r(S)(1-S)+(1-r(S))S\)). So PP checks that the predictor's residuals behave the same way across groups, which is what predictive parity is about.

In all three cases, 0 in the infinite-data limit is implied by the corresponding distributional criterion but does not imply it, since each statistic only compares one average.

### (b) Fairness through unawareness

Features: every column except `income` (the label) and `Z`. That leaves the race columns and `sex` in; `sex` is not the sensitive attribute in parts (b)–(c). Model: `HistGradientBoostingClassifier` (300 iterations, learning rate 0.1), 80/20 train/test split stratified on the label. "Accuracy" uses the 0.5 threshold.

| Test set (\(n=9{,}045\)) | Accuracy | DP | EO | PP |
|---|---|---|---|---|
| \(\hat f_{\text{FTU}}(x)\) | **84.5%** | −0.165 | −0.179 | −0.243 |

The accuracy is above the 83% target. The classifier is far from fair even though it never sees \(Z\): it gives the \(Z=1\) group an average score of 0.080 against 0.246 for \(Z=0\).

The reason is that the features include proxies for \(Z\). In this data \(Z\) changes the race columns (corr(Z, `race_Other`) = 0.81, corr(Z, `race_White`) = −0.69; nothing else has |corr| above 0.02), so race plays the role of \(W\). \(Z\) also affects the *recorded* label strongly: \(P(Y=1\mid Z=1)=0.036\) vs. \(P(Y=1\mid Z=0)=0.295\) on the test set. Since \(Z\) predicts \(Y\), the classifier learns to use \(W\) to infer \(Z\), which pulls the \(Z\)-driven measurement error into its predictions.

### (c) Using \(Z\), then marginalizing it out

Fit the same model with \(Z\) as an extra feature, then \(\hat f^{\text{inv}}(x)=\tfrac12[\hat f(x,0)+\hat f(x,1)]\) (I average the predicted probabilities; \(Z\) is binary, so \(|Z|=2\)).

| Test set | Accuracy | DP | EO | PP |
|---|---|---|---|---|
| \(\hat f_{\text{FTU}}(x)\) (from (b)) | 84.5% | −0.165 | −0.179 | −0.243 |
| \(\hat f^{\text{inv}}(x)\) | **83.5%** | **+0.0005** | +0.064 | −0.150 |
| \(\hat f(x,z)\) with the true \(z\) (reference) | 85.5% | −0.256 | −0.301 | −0.295 |

- **Accuracy:** 83.5%, above the 81% target and one point below FTU. We give up a little accuracy because \(\hat f^{\text{inv}}\) deliberately ignores the (real, predictive) association between \(Z\) and the recorded label.
- **DP** drops from −0.165 to essentially 0 (average scores 0.163 vs. 0.162).
- **EO** shrinks from −0.179 to +0.064 and flips sign. **PP** shrinks from −0.243 to −0.150 but is still clearly nonzero.

So deliberately *using* \(Z\) and then averaging it out is much fairer than leaving \(Z\) out. When \(Z\) is available as a feature, the model attributes the \(Z\)-effect on \(Y\) to \(Z\) itself instead of to its proxies \(W\); averaging over \(Z\) then removes that effect, and by (d) what's left depends only on \(P\).

Why EO and PP aren't 0: by (d) \(\hat f^{\text{inv}}\) is (approximately) a function of \(P\), and \(P\perp Z\) in fig. 1, so independence (DP) is exactly what we should expect. But \(Y\) itself depends on \(Z\), so conditioning on \(Y\) opens the collider \(P\to\tilde Y\to Y\leftarrow Z\). Among people recorded as \(Y=1\), those with \(Z=1\) (whose high incomes are rarely recorded) must have had especially strong \(P\), so they get higher scores, giving EO > 0. Similarly the residual \(|Y-S|\) involves \(Y\), whose base rate differs hugely between groups, so PP ≠ 0. With a \(Z\)-dependent label we can't satisfy independence and separation/sufficiency at the same time; \(\hat f^{\text{inv}}\) picks independence, which is the natural target here because the \(Z\)-dependence of \(Y\) is measurement error rather than a real difference in \(\tilde Y\).

### (d) Proof that \(f^{\text{inv}}\) depends only on \(P\)

The graph in fig. 1 has edges \(P\to\tilde Y\), \(\tilde Y\to Y\), \(Z\to Y\), \(Z\to W\), and \(X=(P,W)\). Then
\[
f(x,z)=\Pr(Y=1\mid P=p,W=w,Z=z).
\]

**Claim: \(Y\perp W\mid (P,Z)\).** The only path between \(W\) and \(Y\) is \(W\leftarrow Z\to Y\). (Any other route would have to go through \(Z\) as well, since \(W\)'s only neighbor is \(Z\).) \(Z\) is a non-collider on this path and we condition on it, so the path is blocked. Conditioning on \(P\) doesn't open anything: \(P\) is not a collider and not a descendant of a collider on a \(W\)–\(Y\) path. So \(W\) and \(Y\) are d-separated given \(\{P,Z\}\), and by the global Markov property \(Y\perp W\mid P,Z\).

Therefore, for every \((p,w,z)\),
\[
f(x,z)=\Pr(Y=1\mid P=p,Z=z)=:h(p,z),
\]
which does not depend on \(w\). (Explicitly, \(h(p,z)=\sum_{\tilde y}\Pr(Y=1\mid\tilde Y=\tilde y,Z=z)\Pr(\tilde Y=\tilde y\mid P=p)\), using \(\tilde Y\perp Z\mid P\), which holds because the only \(\tilde Y\)–\(Z\) path, \(\tilde Y\to Y\leftarrow Z\), is blocked at the collider \(Y\).) Hence
\[
f^{\text{inv}}(x)=\frac1{|\mathcal Z|}\sum_{z\in\mathcal Z}f(x,z)=\frac1{|\mathcal Z|}\sum_{z\in\mathcal Z}h(p,z),
\]
which is a function of \(p\) only. \(\blacksquare\)

A consequence: \(P\perp Z\) (their only connecting path \(P\to\tilde Y\to Y\leftarrow Z\) has an unconditioned collider), so \(f^{\text{inv}}(X)\perp Z\), and the population classifier satisfies demographic parity exactly. This is what we saw in (c), DP ≈ 0.0005. In contrast \(f_{\text{FTU}}(x)=\Pr(Y=1\mid P=p,W=w)=\sum_z h(p,z)\Pr(Z=z\mid W=w)\) depends on \(w\), and \(W\) is correlated with \(Z\), so FTU violates demographic parity.

### (e) Using the real attribute `sex`

Drop `Z` and treat `sex` as the sensitive attribute (`sex = 1` is female: all 2,090 rows with `relationship_Wife = 1` have `sex = 1`). FTU uses all remaining features except `sex`; \(\hat f(x,\text{sex})\) adds `sex` back, and \(\hat f^{\text{inv}}\) averages over `sex` ∈ {0, 1}. Test-set base rates: \(P(Y=1\mid\text{female})=0.110\), \(P(Y=1\mid\text{male})=0.192\).

| Test set, sensitive = `sex` | Accuracy | DP | EO | PP |
|---|---|---|---|---|
| \(\hat f_{\text{FTU}}(x)\) | 84.5% | −0.057 | −0.071 | −0.071 |
| \(\hat f^{\text{inv}}(x)\) | 84.5% | −0.056 | −0.070 | −0.070 |
| \(\hat f(x,\text{sex})\) (reference) | 84.5% | −0.059 | −0.075 | −0.072 |

(The three models make different predictions: \(\hat f_{\text{FTU}}\) and \(\hat f(x,\text{sex})\) disagree on 76 test points and \(\hat f^{\text{inv}}\) and \(\hat f(x,\text{sex})\) on 22. They happen to get the same number right, 7,641 of 9,045.)

With the real attribute, marginalizing does almost nothing: all three classifiers have essentially the same accuracy and the same disparities (DP ≈ −0.057). That is very different from the synthetic case, where \(\hat f^{\text{inv}}\) removed DP entirely. Two reasons:

1. **The model barely uses `sex` directly.** The other features already carry almost all the information about sex (e.g. `relationship_Husband`/`relationship_Wife` determine it for married people, and occupation and hours worked are strongly associated with it). So \(\hat f(x,0)\approx\hat f(x,1)\), and averaging changes little.
2. **The causal structure is not fig. 1.** The guarantee in (d) needed every feature to be either a "clean" \(P\) (independent of \(Z\)) or a pure proxy \(W\) with no path to \(Y\) except through \(Z\). For sex, many features are *mediators*: sex affects occupation, hours, marital status, and so on, and these affect income. Then \(f^{\text{inv}}\) still depends on features that depend on sex, so it isn't independent of sex, and we can't separate "measurement error" from real downstream differences just by averaging over the attribute.

So the trick of using the sensitive attribute and then marginalizing it works when the attribute's influence on the label is a direct effect (like the synthetic measurement error) and the other features relate to it only as proxies. It is not a general fix: with real attributes whose effects run through the other features, deciding which paths are acceptable needs an explicit causal model.
