from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from sklearn.model_selection import KFold, cross_validate

# Find the dataset files relative to this script.
folder = Path(__file__).resolve().parent
data_folder = folder / 'data'
train_zip = pd.read_csv(data_folder / 'phase2_train_with_zip.csv')

# Build two feature sets: one with ZIP code columns and one without them.
base_columns = [c for c in train_zip.columns if not c.startswith('zipcode_') and c not in ('price', 'price_log1p', 'split')]
zip_columns = [c for c in train_zip.columns if c not in ('price', 'price_log1p', 'split')]
y = train_zip['price']

# Use shuffled 5-fold cross-validation for a consistent comparison.
cv = KFold(n_splits=5, shuffle=True, random_state=42)
for label, cols in [('Original 45 features', base_columns), ('With ZIP codes', zip_columns)]:
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    scores = cross_validate(model, train_zip[cols], y, cv=cv,
        scoring={'r2':'r2','mae':'neg_mean_absolute_error','mse':'neg_mean_squared_error'},n_jobs=1)

    print(label, 'features:',len(cols))
    print('Mean CV R2:',round(scores['test_r2'].mean(),4))
    print('Mean CV MAE: $'+format(-scores['test_mae'].mean(),',.2f'))
    print('Pooled CV RMSE: $'+format(np.sqrt(-scores['test_mse'].mean()),',.2f'))

# Compare the original and ZIP-code datasets on a separate test set.
datasets = [
    ("Original", "phase2_train.csv", "phase2_test.csv"),
    ("With ZIP codes", "phase2_train_with_zip.csv",
     "phase2_test_with_zip.csv")
]
for name, train_file, test_file in datasets:
    train = pd.read_csv(data_folder / train_file)
    test = pd.read_csv(data_folder / test_file)

    # Training features exclude the target and metadata columns.
    X_train = train.drop(
        columns=["price", "price_log1p", "split"],
        errors="ignore"
    )
    y_train = train["price"]

    # Use the same column rule for the test features.
    X_test = test.drop(
        columns=["price", "price_log1p", "split"],
        errors="ignore"
    )
    y_test = test["price"]

    # Train a reproducible random forest with 100 trees.
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    # Print performance metrics for this dataset.
    print(f"\n{name}")
    print("Test R²:", r2_score(y_test, predictions))
    print("Test MAE:", mean_absolute_error(y_test, predictions))
    print("Test RMSE:", np.sqrt(
        mean_squared_error(y_test, predictions)
    ))
