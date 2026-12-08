"""
Support Vector Regression (SVR) for house price prediction
Phase 3 - individual model: SVR

Requirements: pip install pandas numpy scikit-learn matplotlib scipy
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (RandomizedSearchCV, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------
# 1. CONFIGURATIONS
# ----------------------------------------------------------------------
CSV_PATH = "modified_data.csv" 
TARGET = "price" 
RANDOM_STATE = 42 
TEST_SIZE = 0.2 
N_TUNE_MAX = 5000 
N_ITER = 40 
LOG_TARGET = True
DROP_COLS = ["price_per_sqft", "date", "street"]
OUT_DIR = "svr_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# 2. LOAD DATA
# ----------------------------------------------------------------------
df = pd.read_csv(CSV_PATH)
print("Shape:", df.shape)
print(df.dtypes, "\n")

if TARGET not in df.columns:
    raise SystemExit(f"TARGET '{TARGET}' not found. Columns: {list(df.columns)}")

df = df.drop_duplicates().dropna(subset=[TARGET])
n0 = len(df)
df = df[df[TARGET] > 0]                      # 49 rows have price = 0 (invalid)
print(f"Removed {n0 - len(df)} rows with non-positive price")

if OUTLIER_QUANTILE:
    cap = df[TARGET].quantile(OUTLIER_QUANTILE)
    n1 = len(df)
    df = df[df[TARGET] <= cap]
    print(f"Removed {n1 - len(df)} rows with price above {cap:,.0f}")

# Light feature engineering from the raw columns
df["house_age"] = 2014 - df["yr_built"]      # data was collected in 2014
df["was_renovated"] = (df["yr_renovated"] > 0).astype(int)
df["has_basement"] = (df["sqft_basement"] > 0).astype(int)
df = df.drop(columns=["yr_renovated", "yr_built"])

# Log-transform right-skewed size features. Without this, a few huge houses
# (e.g. 13,540 sqft) make the linear/RBF model extrapolate wildly, and with a
# log target one bad prediction explodes (we saw a $24M prediction for a $2.3M house).
for c in ["sqft_living", "sqft_lot", "sqft_above", "sqft_basement"]:
    df[c] = np.log1p(df[c])

X = df.drop(columns=[TARGET] + [c for c in DROP_COLS if c in df.columns])
y = df[TARGET].astype(float)

# Drop ID-like / very high-cardinality text columns (they hurt one-hot encoding)
drop_cols = [c for c in X.select_dtypes(exclude="number").columns
             if X[c].nunique() > 100]
drop_cols += [c for c in X.columns if c.lower() in ("id", "index")]
X = X.drop(columns=list(set(drop_cols)))
print("Dropped columns:", drop_cols)

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()
print("Numeric:", num_cols)
print("Categorical:", cat_cols, "\n")

# ----------------------------------------------------------------------
# 3. TRAIN / TEST SPLIT
# ----------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

# ----------------------------------------------------------------------
# 4. PIPELINE (scaling is mandatory for SVR)
# ----------------------------------------------------------------------
preprocess = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

# Target is also standardized so C and epsilon have a consistent scale
target_transformer = (
    Pipeline([("log", FunctionTransformer(np.log1p, np.expm1)),
              ("sc", StandardScaler())])
    if LOG_TARGET else StandardScaler()
)

model = TransformedTargetRegressor(
    regressor=Pipeline([("prep", preprocess), ("svr", SVR())]),
    transformer=target_transformer,
)

# ----------------------------------------------------------------------
# 5. HYPERPARAMETER TUNING (randomized search, 5-fold CV)
# ----------------------------------------------------------------------
param_dist = {
    "regressor__svr__kernel": ["linear", "rbf"],
    "regressor__svr__C": loguniform(0.1, 30),
    "regressor__svr__epsilon": [0.01, 0.05, 0.1, 0.2, 0.5],
    "regressor__svr__gamma": ["scale", "auto", 0.001, 0.01, 0.1],
}

if len(X_train) > N_TUNE_MAX:
    idx = X_train.sample(N_TUNE_MAX, random_state=RANDOM_STATE).index
    X_tune, y_tune = X_train.loc[idx], y_train.loc[idx]
    print(f"Tuning on a subsample of {N_TUNE_MAX} rows (speed).")
else:
    X_tune, y_tune = X_train, y_train

search = RandomizedSearchCV(
    model, param_dist, n_iter=N_ITER, cv=5,
    scoring="neg_mean_absolute_error",   # robust to remaining outliers
    random_state=RANDOM_STATE, n_jobs=-1, verbose=1, refit=False,
)
search.fit(X_tune, y_tune)
print("\nBest params:", search.best_params_)
print("Best CV MAE:", -search.best_score_)

# Refit best configuration on the FULL training set
best_model = clone(model).set_params(**search.best_params_)
best_model.fit(X_train, y_train)

# ----------------------------------------------------------------------
# 6. EVALUATION
# ----------------------------------------------------------------------
def metrics(y_true, y_pred, n_features):
    n = len(y_true)
    r2 = r2_score(y_true, y_pred)
    adj = 1 - (1 - r2) * (n - 1) / (n - n_features - 1)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2,
        "Adj_R2": adj,
        "MAPE_%": np.mean(np.abs((y_true - y_pred) / y_true)) * 100,
    }

n_feat = best_model.regressor_.named_steps["prep"].transform(X_train.head(5)).shape[1]
pred_train = best_model.predict(X_train)
pred_test = best_model.predict(X_test)

results = pd.DataFrame({
    "Train": metrics(y_train, pred_train, n_feat),
    "Test": metrics(y_test, pred_test, n_feat),
}).round(4)
print("\n", results)
results.to_csv(f"{OUT_DIR}/svr_metrics.csv")

cv_r2 = cross_val_score(clone(best_model), X_train, y_train, cv=5, scoring="r2")
print(f"\n5-fold CV R2 on training set: {cv_r2.mean():.4f} +/- {cv_r2.std():.4f}")

# Kernel comparison from the search results (supports your analysis section)
cv_res = pd.DataFrame(search.cv_results_)
cv_res["MAE"] = -cv_res["mean_test_score"]
kernel_summary = (cv_res.groupby("param_regressor__svr__kernel")["MAE"]
                  .agg(["min", "mean", "count"]).round(2))
print("\nCV MAE by kernel:\n", kernel_summary)
kernel_summary.to_csv(f"{OUT_DIR}/kernel_comparison.csv")

# ----------------------------------------------------------------------
# 7. PLOTS
# ----------------------------------------------------------------------
resid = y_test - pred_test

fig, ax = plt.subplots(2, 2, figsize=(12, 10))

ax[0, 0].scatter(y_test, pred_test, alpha=0.4)
lims = [min(y_test.min(), pred_test.min()), max(y_test.max(), pred_test.max())]
ax[0, 0].plot(lims, lims, "r--")
ax[0, 0].set(xlabel="Actual price", ylabel="Predicted price",
             title="Predicted vs Actual (test set)")

ax[0, 1].scatter(pred_test, resid, alpha=0.4)
ax[0, 1].axhline(0, color="r", ls="--")
ax[0, 1].set(xlabel="Predicted price", ylabel="Residual",
             title="Residuals vs Predicted")

ax[1, 0].hist(resid, bins=40, edgecolor="k")
ax[1, 0].set(xlabel="Residual", ylabel="Count", title="Residual distribution")

for k, g in cv_res.groupby("param_regressor__svr__kernel"):
    ax[1, 1].scatter(g["param_regressor__svr__C"].astype(float), g["MAE"], label=k)
ax[1, 1].set_xscale("log")
ax[1, 1].set(xlabel="C (log scale)", ylabel="CV MAE",
             title="Sensitivity to C by kernel")
ax[1, 1].legend()

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/svr_diagnostics.png", dpi=150)
plt.show()
plt.close()

# Permutation importance (RBF SVR has no coefficients)
X_pi, y_pi = (X_test, y_test) if len(X_test) <= 2000 else \
    (X_test.sample(2000, random_state=RANDOM_STATE),
     y_test.loc[X_test.sample(2000, random_state=RANDOM_STATE).index])
pi = permutation_importance(best_model, X_pi, y_pi, n_repeats=5,
                            random_state=RANDOM_STATE, n_jobs=-1,
                            scoring="neg_root_mean_squared_error")
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values()
imp.tail(15).plot.barh(figsize=(8, 6))
plt.xlabel("Increase in RMSE when feature is shuffled")
plt.title("Permutation importance (top 15)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/svr_permutation_importance.png", dpi=150)
plt.show()
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(6.4, 4.0))
ax[0].hist(y / 1e3, bins=40, color="#FF9973", edgecolor="white")
ax[0].set(title="Price ($K)", xlabel="Sale price ($K)", ylabel="Properties")
ax[1].hist(np.log1p(y), bins=40, color="#00B3B0", edgecolor="white")
ax[1].set(title="log(1 + price)", xlabel="Log of sale price")
fig.suptitle("Target Transformation: Reducing Right Skew", fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/price_log.png", dpi=200)
plt.close()

bands = pd.cut(y_test, [0, 400000, 700000, 1e9],
               labels=[r"<\$400K", r"\$400K-\$700K", r">\$700K"])
mae_by_band = (pd.DataFrame({"actual": y_test, "pred": pred_test, "band": bands})
               .groupby("band", observed=True)
               .apply(lambda d: np.abs(d.actual - d.pred).mean()))

fig, ax = plt.subplots(figsize=(4.8, 3.43))
bars = ax.bar(mae_by_band.index.astype(str), mae_by_band / 1e3,
              color=["#00B3B0", "#E898AC", "#FF9973"], edgecolor="white")
for r, v in zip(bars, mae_by_band / 1e3):
    ax.text(r.get_x() + r.get_width() / 2, v + 3, f"\\${v:,.0f}K",
            ha="center", fontsize=9, fontweight="bold")
ax.set(ylabel="Test MAE ($K)", xlabel="Actual price range",
       title="Error Grows with Price")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/mae_band.png", dpi=200)
plt.close()

print(f"\nDone. Tables and figures saved in ./{OUT_DIR}/")
