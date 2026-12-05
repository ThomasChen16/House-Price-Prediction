import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (
    RandomizedSearchCV,
    KFold
)
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# Load ZIP-code datasets
train = pd.read_csv("data/phase2_train_with_zip.csv")
test = pd.read_csv("data/phase2_test_with_zip.csv")

X_train = train.drop(
    columns=["price", "price_log1p", "split"],
    errors="ignore"
)
y_train = train["price"]

X_test = test.drop(
    columns=["price", "price_log1p", "split"],
    errors="ignore"
)
y_test = test["price"]

# Base model
rf = RandomForestRegressor(
    random_state=42,
    n_jobs=1
)

# Hyperparameter search space
param_grid = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [10, 15, 20, 25, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": [0.5, 0.75, 1.0]
}

# Cross-validation
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Randomized hyperparameter search
search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid,
    n_iter=40,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("Starting hyperparameter tuning...")

search.fit(X_train, y_train)

print("\nBEST PARAMETERS")
print(search.best_params_)

print("\nBEST CROSS-VALIDATION RMSE")
print(-search.best_score_)

# Evaluate best model
best_model = search.best_estimator_

train_predictions = best_model.predict(X_train)
test_predictions = best_model.predict(X_test)

print("\nTUNED MODEL PERFORMANCE")

print(
    "Training R²:",
    r2_score(y_train, train_predictions)
)

print(
    "Testing R²:",
    r2_score(y_test, test_predictions)
)

print(
    "Testing MAE:",
    mean_absolute_error(y_test, test_predictions)
)

print(
    "Testing RMSE:",
    np.sqrt(mean_squared_error(y_test, test_predictions))
)