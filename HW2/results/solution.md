# STAT 37711 — Homework 2

## 1. Heteroskedastic Gaussian regression for taxi duration

### (a) Link functions

Let the network return two unconstrained outputs \((a(x),b(x))\). Set
\[
 f_\mu(x)=a(x),\qquad f_\sigma(x)=\operatorname{softplus}(b(x))+\epsilon,
\]
where \(\epsilon>0\) keeps the standard deviation strictly positive. An exponential link would also work, but I went with softplus since it grows linearly instead of exponentially, so the gradients stay better behaved.

### (b) Training loss

Under \(Y_i\mid X_i=x_i\sim\mathcal N(f_\mu(x_i),f_\sigma(x_i)^2)\), minimize the negative log likelihood
\[
 L(\theta)=\frac1n\sum_{i=1}^n\left[\frac12\log(2\pi f_\sigma(x_i)^2)+\frac{(y_i-f_\mu(x_i))^2}{2f_\sigma(x_i)^2}\right].
\]

### (c) Model and split

The supplied Parquet file has 523,554 rows, seven standardized features, and trip duration in minutes. I used a seeded random 80/10/10 train/validation/test split (418,843 / 52,355 / 52,356 rows). Features and the target were standardized using training-set statistics. The network has two ReLU hidden layers (128 and 64 units) and a two-output head; the standard-deviation output uses softplus. I trained with AdamW (learning rate 0.001, weight decay 0.0001, batch size 2,048) on the Gaussian negative log likelihood for up to 35 epochs, keeping the weights with the lowest validation loss. Early stopping (patience 5) never kicked in, so the run used all 35 epochs.

### (d) Probability of a trip under 45 minutes

For a fitted trip with features \(x\),
\[
 \widehat P(Y<45\mid X=x)=\Phi\!\left(\frac{45-f_\mu(x)}{f_\sigma(x)}\right),
\]
where \(\Phi\) is the standard normal CDF.

### (e) Held-out evaluation

| Method | Brier score | Log loss | Accuracy at 0.5 |
|---|---:|---:|---:|
| Heteroskedastic Gaussian MLP | 0.002745 | 0.021062 | 0.996791 |
| Constant training prevalence | 0.004033 | 0.026365 | 0.995951 |

About 99.6% of test trips were under 45 minutes, so accuracy is not very informative here (always predicting "under 45" already gets 99.6%). Brier score and log loss are better for comparing the probabilities, and the MLP beats the constant baseline on both. The MLP's test RMSE for the conditional-mean prediction was 4.03 minutes, and its mean predicted conditional standard deviation was 3.58 minutes.

## 2. Encoding retail transaction categories

### (a) Cardinality and split

There are 3,665 unique StockCode values and 4,339 unique CustomerID values. A dense one-hot matrix would have 8,004 columns and about 3.18 billion entries for all rows (roughly 25.5 GB as float64), so a dense one-hot encoding is impractical. A sparse one-hot matrix would be fine memory-wise, though. I used a seeded row-level 80/10/10 split (318,339 / 39,792 / 39,793 rows).

Quantity is highly right-skewed (median 6, 99th percentile 120, maximum 80,995). I modeled \(\log(1+\text{Quantity})\) and used squared error on that scale, then evaluated log-scale RMSE/R² and quantity-scale MAE. All quantities in the file are at least 1, so nothing gets dropped, and the log keeps the few huge orders from dominating the loss.

### (b) Target encoding

For each category, the encoding is a smoothed training mean of \(\log(1+\text{Quantity})\):
\[
 \tilde\mu_c=\frac{\sum_{i:c_i=c}z_i+20\bar z}{n_c+20},\quad z_i=\log(1+q_i).
\]
The training encodings are generated out of fold (five folds) to prevent a row's outcome from leaking into its own feature. I fit ridge regression on the two encodings and picked \(\alpha=100\) by validation RMSE (in practice the validation RMSE barely moved across \(\alpha\in\{0.01,\dots,100\}\), since there are only two features). Test RMSE on the log scale was 0.6052, quantity MAE was 7.381, and log-scale \(R^2\) was 0.6422.

### (c) Category embeddings

The neural model maps StockCode and CustomerID to separate 16-dimensional embeddings, concatenates them, and passes them through 64- and 32-unit ReLU layers with dropout 0.1 and a scalar output. Training used AdamW (learning rate 0.003, batch size 4,096, up to 20 epochs), keeping the weights with the best validation loss. Unknown validation/test categories map to a reserved index.

Test metrics: log-scale RMSE 0.5395, quantity MAE 6.518, and log-scale \(R^2=0.7157\).

### (d) Embeddings plus target encodings

I concatenated the two smoothed target-encoded values onto the embedding vectors before the dense layers (using the out-of-fold encodings for the training rows). Test metrics were log-scale RMSE 0.5399, quantity MAE 6.568, and log-scale \(R^2=0.7152\).

### (e) Comparison and intuition

| Model | Test RMSE, log1p scale | Test MAE, quantity scale | Test \(R^2\), log1p scale |
|---|---:|---:|---:|
| Target encoding + ridge | 0.6052 | 7.381 | 0.6422 |
| Embeddings | **0.5395** | **6.518** | **0.7157** |
| Embeddings + target encodings | 0.5399 | 6.568 | 0.7152 |

Embeddings do best on the test set. A target encoding collapses each category into one number (its average outcome), while an embedding gives each category a vector that the network can combine nonlinearly with the other category, so it can pick up things like a particular customer ordering a lot of a particular kind of item. Adding the target encodings on top basically made no difference (slightly better on validation, slightly worse on test), which suggests the embeddings already capture the per-category averages. The test set was only used for this final comparison, not for tuning.

## 3. Random Kitchen Sinks and one-hidden-layer MLP

### (a) Training data

`problem3_training_data.png` colors each training point by its response. The response looks like a smooth nonlinear surface: there is a low basin around \((x_1,x_2)\approx(-1.5,0)\), and \(y\) gets larger toward the top and bottom edges, with the highest values near \(x_1\approx 1.5\) at \(x_2=\pm3\).

### (b) RKS with ridge regression

I used paired sine/cosine random features, with projection scale \(\sigma=1\), ridge penalty \(\lambda=0.01\), and swept the total number of random features \(D\). The same seeded random projections were used across the sweep. The selected model is \(D=32\), which has the lowest validation MSE.

| D | Training MSE | Validation MSE |
|---:|---:|---:|
| 32 | 0.03253 | **0.03648** |
| 64 | 0.03192 | 0.03770 |
| 128 | 0.03059 | 0.03797 |
| 256 | 0.03011 | 0.03855 |
| 512 | 0.02958 | 0.04068 |
| 1,024 | 0.02909 | 0.04338 |

Training error keeps going down as features are added, but validation error goes up, which is what you would expect from overfitting with only 600 training points. Since the smallest \(D\) in the sweep was the best, a smaller \(D\) or a larger \(\lambda\) might do slightly better still. Training and validation sweep plots are provided.

### (c) One-hidden-layer MLP

I used a tanh hidden layer, Adam (learning rate 0.01, weight decay 0.0001, batch size 128), and early stopping on validation MSE (patience 35). I swept hidden width.

| Hidden units | Training MSE | Validation MSE |
|---:|---:|---:|
| 8 | 0.04076 | 0.04452 |
| 16 | 0.03626 | 0.03804 |
| 32 | 0.03694 | 0.03865 |
| 64 | 0.03634 | 0.03877 |
| 128 | 0.03530 | **0.03718** |

The 128-unit model has the lowest validation MSE, although everything from 16 units up is within about 0.0015 of it. Training and validation sweep plots are provided.

### (d) Comparison, refit, and test predictions

The best validation MSE is 0.03648 for RKS and 0.03718 for the MLP, so RKS is slightly better on this split, but the gap is small. Both fitted surfaces (`problem3_rks_surface.png`, `problem3_mlp_surface.png`) pick up the basin on the left and the high values along the top and bottom edges. The main difference is in how they get there: RKS uses a fixed random nonlinear basis and only fits a linear model on top, while the MLP learns its hidden features, which is more flexible but needs iterative training and early stopping.

For the final test predictions, I refit the selected RKS and MLP settings on train + validation combined (the MLP for the same 236 epochs it took on the original split), then predicted the test rows in their original order. Each file has one prediction per line, no header:

- `rks test predictions.csv`
- `mlp test predictions.csv`

### Reproducibility

`run_hw2.py` reads the data from `data/`, does the splits and model fitting with seed 42, and writes the metric JSON files, plots, and the two prediction CSVs to `results/`. Required packages are listed in `requirements.txt`.
