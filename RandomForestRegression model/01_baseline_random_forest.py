import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# Load datasets relative to this script
folder = Path(__file__).resolve().parent
data_folder = folder / "data"

train_path = data_folder / "phase2_train.csv"
test_path = data_folder / "phase2_test.csv"

print("Training file:", train_path)
print("Testing file:", test_path)

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)

print("Training rows:", len(train))
print("Testing rows:", len(test))


# Separate features and target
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

# Create model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train model
model.fit(X_train, y_train)

# Generate predictions
train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, test_predictions)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, test_predictions)

print("\nBASELINE MODEL PERFORMANCE")
print("Training R²:", r2_score(y_train, train_predictions))
print("Testing R²:", r2_score(y_test, test_predictions))
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)

# Analyze prediction errors
results = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": test_predictions
})

# Include original feature values alongside predictions
error_details = X_test.copy().reset_index(drop=True)

error_details["Actual"] = y_test.to_numpy()
error_details["Predicted"] = test_predictions
error_details["Absolute_Error"] = abs(
    error_details["Actual"] - error_details["Predicted"]
)

# Identify all one-hot-encoded city columns
city_columns = [
    col for col in X_test.columns
    if col.startswith("city_")
]

# Recover each house's city from one-hot encoding
error_details["City"] = (
    X_test[city_columns]
    .idxmax(axis=1)
    .str.replace("city_", "", regex=False)
    .to_numpy()
)

# Show worst predictions and their cities
print(
    error_details.nlargest(
        10, "Absolute_Error"
    )[
        [
            "Actual",
            "Predicted",
            "Absolute_Error",
            "City",
            "sqft_living",
            "bathrooms",
            "view"
        ]
    ].round(2).to_string(index=False)
)

# Show the largest errors and relevant features
columns_to_show = [
    "Actual",
    "Predicted",
    "Absolute_Error",
    "sqft_living",
    "bathrooms",
    "bedrooms",
    "house_age",
    "waterfront",
    "view"
]

print("\nTOP 10 ERRORS WITH HOUSE FEATURES")
print(
    error_details.nlargest(
        10, "Absolute_Error"
    )[columns_to_show].round(2).to_string(index=False)
)

results["Absolute_Error"] = abs(
    results["Actual"] - results["Predicted"]
)

results["Price_Range"] = pd.cut(
    results["Actual"],
    bins=[0, 300000, 600000, 1000000, np.inf],
    labels=[
        "Under $300K",
        "$300K-$600K",
        "$600K-$1M",
        "Over $1M"
    ]
)

summary = results.groupby(
    "Price_Range",
    observed=True
).agg(
    Houses=("Actual", "count"),
    MAE=("Absolute_Error", "mean"),
    Average_Actual=("Actual", "mean"),
    Average_Predicted=("Predicted", "mean")
)

print("\nERROR ANALYSIS BY PRICE RANGE")
print(summary.round(2))

print("\nTOP 10 LARGEST ERRORS")
print(results.nlargest(10, "Absolute_Error").round(2))