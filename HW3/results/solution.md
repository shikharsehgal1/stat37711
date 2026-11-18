# STAT 37711 — Homework 3

## 1. Poisson boosting

### (a)

**i. Why Poisson.** \(Y\) is a count (a non-negative integer), and the Poisson is the simplest distribution supported on \(\{0,1,2,\dots\}\). It has a single parameter, the mean \(\mu(x)=E[Y\mid X=x]\), so we only have to learn one function of \(x\), and that is exactly what boosting does. Its variance equals its mean, which is a reasonable default for counts since larger counts usually vary more. A Gaussian model, by contrast, would put mass on negative and non-integer values.

**ii. Why exp.** The Poisson rate has to be positive, but a sum of regression trees \(f(x)=\sum_j\lambda_jh_j(x)\) can take any real value. \(\exp\) maps \(\mathbb R\) onto \((0,\infty)\), so every \(f\) gives a valid rate and we can fit \(f\) without any constraints. It is also the canonical link for the Poisson (the natural parameter is \(\log\mu\)), which makes the loss convex in \(f\) and gives the gradient below its simple form. The trees then act multiplicatively on the rate, e.g. one tree adding 0.1 to \(f\) multiplies the expected count by \(e^{0.1}\).

### (b) Loss

With \(\mu=e^{f(x)}\), \(P(Y=y\mid X=x)=e^{-\mu}\mu^y/y!\). The loss is the negative log likelihood:
\[
L(y,f(x)) = -\log P(Y=y\mid X=x) = e^{f(x)} - y\,f(x) + \log(y!),
\]
and the empirical risk being minimized is \(\frac1n\sum_{i=1}^n\left[e^{f(x_i)}-y_if(x_i)\right]\). The \(\log(y!)\) term doesn't depend on \(f\), so it can be dropped.

### (c) Gradient

\[
\frac{dL}{df(x)} = e^{f(x)} - y .
\]
The negative gradient \(y-e^{f(x)}\) is just the residual on the count scale: observed count minus predicted mean.

### (d) Choosing each \(h_j\)

1. Initialize with the best constant: \(f_0(x)=\log\bar y\). This is the minimizer of \(\sum_i[e^c-y_ic]\).
2. For \(m=1,\dots,M\):
   - Compute the pseudo-residuals at the current fit, \(r_i=-\frac{dL}{df}\big|_{f=f_{m-1}(x_i)}=y_i-e^{f_{m-1}(x_i)}\).
   - Fit a regression tree \(h_m\) (limited depth, e.g. 3–5) to \(\{(x_i,r_i)\}\) by least squares. This picks the tree that points closest to the negative gradient direction in function space.
   - Pick the step size by line search on the actual Poisson loss, \(\lambda_m=\arg\min_\lambda\sum_i L(y_i,f_{m-1}(x_i)+\lambda h_m(x_i))\), which is a 1-D convex problem. In practice we also shrink it by a learning rate \(\nu\in(0,1]\) (e.g. 0.1).
   - Update \(f_m=f_{m-1}+\nu\lambda_mh_m\).
3. Choose the number of trees \(M\) (and \(\nu\), tree depth) on held-out data.

A common refinement is to re-solve for the value in each leaf \(R\) separately: \(\gamma_R=\arg\min_\gamma\sum_{x_i\in R}L(y_i,f_{m-1}(x_i)+\gamma)\), which has the closed form \(\gamma_R=\log\frac{\sum_{x_i\in R}y_i}{\sum_{x_i\in R}e^{f_{m-1}(x_i)}}\).

## 2. Hyperparameter selection

### (a) Generalization bound

**Setup.** Using the \(n\) training points, fit one model for each of the \(k\) hyperparameter settings, giving \(h_1,\dots,h_k\). The test set \(T=\{(x_i,y_i)\}_{i=1}^l\) is drawn i.i.d. from the same distribution, independent of the training data. Assume the loss is bounded, \(\ell(h(x),y)\in[0,B]\) (for MSE on wine quality, \(y\in[0,10]\) and predictions can be clipped to \([0,10]\), so \(B=100\); for 0–1 loss \(B=1\)). Let
\[
\hat R(h_j)=\frac1l\sum_{i=1}^l\ell(h_j(x_i),y_i),\qquad R(h_j)=E[\ell(h_j(X),Y)],
\]
and let \(\hat h=h_{\hat j}\) with \(\hat j=\arg\min_j\hat R(h_j)\) be the model the procedure selects.

**Claim.** For any \(\delta\in(0,1)\), with probability at least \(1-\delta\),
\[
\big|\hat R(\hat h)-R(\hat h)\big| \le \max_{j\le k}\big|\hat R(h_j)-R(h_j)\big| \le B\sqrt{\frac{\log(2k/\delta)}{2l}} .
\]

**Proof.** Condition on the training data. Then \(h_1,\dots,h_k\) are fixed functions, and since the test set is independent of the training data it is still i.i.d. from the data distribution. For a fixed \(j\), \(\hat R(h_j)\) is an average of \(l\) i.i.d. variables \(Z_i=\ell(h_j(x_i),y_i)\in[0,B]\) with mean \(R(h_j)\). Hoeffding's inequality gives
\[
P\big(|\hat R(h_j)-R(h_j)|>\epsilon\big)\le 2\exp\!\left(-\frac{2l\epsilon^2}{B^2}\right).
\]
The selected index \(\hat j\) depends on the test set, so we can't apply Hoeffding to \(\hat h\) directly. Instead we use a union bound over the \(k\) candidates:
\[
P\Big(\max_j|\hat R(h_j)-R(h_j)|>\epsilon\Big)\le\sum_{j=1}^kP\big(|\hat R(h_j)-R(h_j)|>\epsilon\big)\le 2k\exp\!\left(-\frac{2l\epsilon^2}{B^2}\right).
\]
Setting the right-hand side equal to \(\delta\) gives \(\epsilon=B\sqrt{\log(2k/\delta)/(2l)}\). Whichever index is selected, \(|\hat R(\hat h)-R(\hat h)|\le\max_j|\hat R(h_j)-R(h_j)|\), so the claim holds conditional on the training data. The bound doesn't depend on the training data, so it also holds unconditionally. \(\blacksquare\)

**Corollary.** On the same event, \(R(\hat h)\le\hat R(\hat h)+\epsilon\le\hat R(h_{j^*})+\epsilon\le R(h_{j^*})+2\epsilon\), where \(j^*\) is the best of the \(k\) in true risk. So the selected model is within \(2B\sqrt{\log(2k/\delta)/(2l)}\) of the best candidate.

The bound depends on \(l\) and \(k\) but not on \(n\). The training set size affects how good the candidates are (\(R(h_{j^*})\)), but not how well the test set estimates their risks. The price of choosing among \(k\) models is only \(\sqrt{\log k}\). Without the selection step (\(k=1\)) we get the usual \(B\sqrt{\log(2/\delta)/(2l)}\).

### (b) Using the same set to select and to evaluate

\(\hat R(\hat h)=\min_j\hat R(h_j)\) is the minimum of \(k\) noisy estimates. Each one is unbiased, but their minimum is biased downward, \(E[\min_j\hat R(h_j)]\le\min_jR(h_j)\), so the reported test error is optimistic. Part (a) says how large the optimism can be: about \(B\sqrt{\log k/l}\). If \(k\) is small compared with \(e^{l}\), the gap is small, but as \(k\) grows relative to \(l\) the bound gets loose and the bias becomes real. Here is an extreme example. Take \(k\) classifiers that guess at random, each with true error \(1/2\), on a test set of size \(l\). Their test errors are roughly \(N(1/2,1/(4l))\), so the best one has a test error of about \(1/2-\sqrt{\log k/(2l)}\), which looks better than chance even though none of them are. If \(k\ge2^l\), some classifier will label the test set perfectly. In effect the test set has become training data for the hyperparameters: we have overfit the test set, and the number we report no longer estimates generalization error. The fix is to select on one held-out set (validation) and report on another one (test) that is touched only once.

### (c) Wine quality: train / validation / test

**Data and split.** The provided `winequality-white.csv` wasn't in my homework folder, so I used the white wine file from the UCI wine quality dataset (4,898 rows, 11 physicochemical features, `quality` as the target). I made a seeded random 70/10/20 split: first 20% held out as test, then 1/8 of the remainder as validation, giving 3,428 train / 490 validation / 980 test rows. Everything is fit on train only, and the loss is MSE.

**Models and grids.** I picked `KNeighborsRegressor` and `RandomForestRegressor`. Both grids have more parameter sets than the 490 validation points.

- **KNN** (496 sets), on standardized features (the scaler is fit on train, because KNN is distance based):
  - `n_neighbors` 1–62: how many neighbors are averaged. Small k gives low bias and high variance.
  - `weights` ∈ {uniform, distance}: whether closer neighbors count more.
  - `p` ∈ {1, 1.5, 2, 3}: the Minkowski distance exponent (1 = Manhattan, 2 = Euclidean).
- **Random forest** (576 sets):
  - `n_estimators` ∈ {50, 150}: number of trees.
  - `max_depth` ∈ {None, 5, 10, 15, 20, 30}: depth limit on each tree.
  - `min_samples_leaf` ∈ {1, 2, 4, 8}: minimum leaf size (smoothing).
  - `max_features` ∈ {0.2, 0.33, 0.5, 0.67, 0.85, 1.0}: fraction of features tried at each split. Smaller values decorrelate the trees; 1.0 is plain bagging.
  - `min_samples_split` ∈ {2, 10}: minimum node size for a split to be considered.

**Results** (from `problem2_metrics.json`):

| Model | # param sets | Selected parameters | Validation MSE | Test MSE |
|---|---:|---|---:|---:|
| KNN | 496 | k=25, distance weights, p=1 | 0.2987 | 0.3686 |
| Random forest | 576 | 150 trees, max_depth=30, min_leaf=1, max_features=0.33, min_split=2 | 0.3009 | 0.3501 |
| Predict training mean | – | – | – | 0.7757 |

The random forest is the better final model on test (MSE 0.350, RMSE ≈ 0.59 quality points), even though KNN had the slightly lower validation score. Both roughly halve the MSE of the constant baseline.

**Validation vs. test risk.** For both models, the validation MSE of the selected configuration is lower than its test MSE (by 0.070 for KNN and 0.049 for RF). The validation number is an optimistic estimate of the selected model's risk, and the test number is the one to report. The scatter plot `problem2_val_vs_test.png` shows all configurations:

- Across the grid the two risks are strongly related (correlation 0.98 for both models), so the validation set ranks configurations well, and the selected models are close to the best possible on test. RF's selection ranks 7th of 576 by test MSE (0.3501 vs. the best 0.3473), and KNN's ranks 57th of 496 (0.3686 vs. 0.3596).
- Almost the whole cloud sits above the diagonal: on average, test MSE exceeds validation MSE by 0.066 (KNN) and 0.051 (RF) across all configurations, not just the selected one. So most of the gap in this run comes from this particular validation set being somewhat "easier" than the test set (it is only 490 points). Only a small extra part comes from selection itself, i.e. from taking the minimum over many configurations as in 2(b). Here that extra part is small (≈0.004 for KNN and essentially none for RF), which matches 2(a): \(\sqrt{\log k/l}\) is small when \(l=490\) and \(k\approx500\). Many of the configurations are also nearly the same model, so the effective number of distinct choices is much smaller than \(k\).

In short, the empirical risk on the validation set of the selected model is a downward-biased estimate of its true risk, while the test set, which was not used for any decision, gives an unbiased estimate.

## 3. Boosting and the number of trees

Setup: the first column (binary 0/1) is the label and the other five columns are features. Each dataset has 500 rows. I used a stratified 70/30 train/test split (seed 42) and scikit-learn's `GradientBoostingClassifier` with default settings (log loss, learning rate 0.1, depth-3 trees), varying only `n_estimators`. The test set is only 150 points, so one test point is 0.67% accuracy. Because of that I also report 5-fold CV accuracy on all 500 rows and a logistic regression baseline. Full staged train/test error curves are in `problem3_error_vs_trees.png`.

### (a) dset0

| Trees | Train acc | Test acc | Train log loss | Test log loss | 5-fold CV acc |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.574 | 0.573 | 0.654 | 0.661 | 0.574 |
| 10 | 0.851 | 0.747 | 0.516 | 0.568 | 0.740 |
| 100 | 0.994 | 0.847 | 0.137 | 0.397 | 0.828 |
| 300 | 1.000 | 0.840 | 0.021 | 0.454 | 0.838 |
| 1000 | 1.000 | 0.853 | 0.000 | 0.876 | 0.832 |

Logistic regression: test accuracy 0.687, CV accuracy 0.642.

Test accuracy improves substantially all the way to about 100 trees (0.57 → 0.75 → 0.85). After that it stays flat at about 0.84–0.85 out to 1000 trees, even though training error hits zero around 100 trees. For classification error, adding many more trees does not hurt: the classic "boosting keeps working after training error hits 0" behavior. The extra trees mostly push up the margins of points that are already classified correctly, so they don't move the decision boundary much. The test log loss does get worse after ~100 trees (0.40 → 0.88), because the predicted probabilities get pushed towards 0/1 and the few mistakes become very confident. So the probabilities overfit, but the classifier doesn't.

### (b) dset1

| Trees | Train acc | Test acc | Train log loss | Test log loss | 5-fold CV acc |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.751 | 0.680 | 0.636 | 0.653 | 0.680 |
| 10 | 0.883 | 0.780 | 0.396 | 0.492 | 0.796 |
| 100 | 0.994 | 0.793 | 0.091 | 0.419 | 0.804 |
| 300 | 1.000 | 0.800 | 0.014 | 0.523 | 0.798 |
| 1000 | 1.000 | 0.787 | 0.000 | 1.035 | 0.792 |

Logistic regression: test accuracy 0.793, CV accuracy 0.824.

Here almost all of the improvement happens in the first ~10 trees. After that, test/CV accuracy stays at about 0.79–0.80 and drifts down slightly by 1000 trees, while training accuracy goes to 100%. The gap between train and test is larger and the extra trees buy nothing: from about 10 trees on, the model is mostly memorizing the training labels. Test log loss again blows up at large numbers of trees (1.04 at 1000). Even with 1000 trees, boosting doesn't beat a plain logistic regression on this dataset.

### (c) What explains the difference

The two datasets have the same shape and similar marginal feature distributions. The difference is in how the label depends on the features:

- **dset0 has a complicated, nonlinear signal.** A linear model does barely better than predicting the majority class (CV accuracy 0.64 vs. 0.57), but boosting reaches about 0.83. The most important feature for boosting (the first feature, i.e. the second column of the file; importance 0.47) has almost zero linear correlation with the label (0.03), yet a boosted model on that feature alone reaches 0.64 CV accuracy. So the label depends on it in a non-monotone way, and there are interactions. Approximating that boundary takes many small trees, so test error keeps going down for a long time.
- **dset1 has a simple, roughly linear signal plus a lot of label noise.** Logistic regression already gets 0.82, and the label is strongly linearly related to the first feature (second column of the file; correlation −0.59). Boosting captures this boundary within ~10 trees. Since the best achievable accuracy seems to be around 0.80–0.82, roughly 18–20% of the labels can't be predicted from \(x\). Every tree after the first few is fitting those noisy labels, which raises the variance without reducing bias. That is why test accuracy stops improving (and slowly degrades) while training error goes to zero.

So the property is the signal-to-noise structure of the data. When the true boundary is complex and the labels are relatively clean, the training loss is still mostly reducing bias, and boosting keeps generalizing as trees are added. When the boundary is simple and the labels are noisy, boosting runs out of signal quickly and the remaining capacity goes into fitting noise. In that case the number of trees (or the learning rate / early stopping) needs to be tuned on held-out data.
