import matplotlib

# Use the Agg (non-interactive) backend so plots can be saved to file
# without a GUI toolkit. The default TkAgg backend crashes in this
# environment because its window-icon file (matplotlib.png) is missing
# from the matplotlib data directory, raising FileNotFoundError when a
# figure is created. Agg must be selected before plotnine (which imports
# matplotlib.pyplot) is imported.
matplotlib.use("TkAgg")

import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from plotnine import *
from mizani.formatters import label_dollar

# Load datasets relative to this script
folder = Path(__file__).resolve().parent

# CSV files are stored in the data subfolder
data_folder = folder / "data"

# Load training and testing datasets
train = pd.read_csv(data_folder / "phase2_train.csv")
test = pd.read_csv(data_folder / "phase2_test.csv")

# Load training and testing datasets with ZIP codes
train_zip = pd.read_csv(data_folder / "phase2_train_with_zip.csv")
test_zip = pd.read_csv(data_folder / "phase2_test_with_zip.csv")

# Define columns to drop for feature extraction
columns_to_drop = ["price", "price_log1p", "split"]

# Drop the target variable from the training features
X_train = train.drop(
    columns=columns_to_drop,
    errors="ignore"
)
# Extract target variable from the training data
y_train = train["price"]

# Drop the target variable from the test features
X_test = test.drop(
    columns=columns_to_drop,
    errors="ignore"
)
# Extract target variable from the training data
y_test = test["price"]

# Do the same thing for the datasets with ZIP codes
X_train_zip = train_zip.drop(
    columns=columns_to_drop,
    errors="ignore"
)
y_train_zip = train_zip["price"]

X_test_zip = test_zip.drop(
    columns=columns_to_drop,
    errors="ignore"
)
y_test_zip = test_zip["price"]


# Baseline Model: Random Forest Regressor
# 100 trees, random state for reproducibility, and use all available cores for parallel processing
baseline_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train the baseline model
baseline_model.fit(X_train, y_train)

# ZIP Model: Random Forest Regressor with ZIP codes
zip_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train the ZIP model
zip_model.fit(X_train_zip, y_train_zip)

# Tuned Model: Random Forest Regressor with hyperparameter tuning
tuned_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features=0.75,
    random_state=42,
    n_jobs=-1
)

# Train the tuned model
tuned_model.fit(X_train_zip, y_train_zip)

# Generate predictions
baseline_predictions = baseline_model.predict(X_test)
zip_predictions = zip_model.predict(X_test_zip)
tuned_predictions = tuned_model.predict(X_test_zip)

print("All three models trained successfully.")

# Evluation Metrics (MAE, MSE, RMSE, R2)
def evaluate_model(name, y_true, y_pred):
    
    return {
        "Model": name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred)
    }
    

# Display results
results = pd.DataFrame([
    evaluate_model("Baseline", y_test, baseline_predictions),
    evaluate_model("With ZIP Codes", y_test_zip, zip_predictions),
    evaluate_model("Tuned", y_test_zip, tuned_predictions)
])

print(results.round(4))

# Create x and y for bar plot
results["Models"] = pd.Categorical(
    results["Model"],
    categories=["Baseline", "With ZIP Codes", "Tuned"],
    ordered=True
)

results["Label"] = results["RMSE"].map(
    lambda x: f"${x:,.0f}"
)

# Bar Plot of the Models and their RMSE
model_comparsion_plot = (
    ggplot(results, aes(
        x="Model",
        y="RMSE",
        fill="Model"
    ))
    + geom_col(width=0.6)
    + geom_text(aes(label="Label"), va="bottom", nudge_y=3000)
    + scale_y_continuous(
        labels=label_dollar(),
        limits=(0, 250000)
    )
    + labs(
        title="Random Forest Model Performance",
        x="Model Configuration",
        y="Testing RMSE"
    )
    + theme_minimal()
    + theme(legend_position="none")
)

# Save and display plot
model_comparsion_plot.save("model_comparison.png", dpi=300, width=8, height=5)
model_comparsion_plot.show()

# Create prediction data
prediction_data = pd.DataFrame({
    "Actual": y_test_zip.to_numpy(),
    "Predicted": tuned_predictions
})

# Scatter plot comparing actual and predicted house values
actual_prediction_plot = (
    ggplot(prediction_data, aes(
        x="Actual",
        y="Predicted"
    ))
    + geom_point(alpha=0.4, color="blue")
    + geom_abline(
        slope=1,
        intercept=0,
        color="red"
    )
    + scale_x_continuous(labels=label_dollar())
    + scale_y_continuous(labels=label_dollar())
    + coord_equal()
    + labs(
        title="Actual vs. Predicted Housing Prices",
        x="Actual Housing Price",
        y="Predicted Housing Price"
    )
    + theme_minimal()
)

# Save and display plot
actual_prediction_plot.save("actual_vs_predicted.png", dpi=300, width=8, height=7)
actual_prediction_plot.show()

# Create R2 data for train and test dataset
r2_data = pd.DataFrame({
    "Dataset": ["Training", "Testing"],
    "R2": [
        r2_score(y_train_zip, tuned_model.predict(X_train_zip)),
        r2_score(y_test_zip, tuned_predictions)
    ]
})

# Format R2 values as text labels for the bar plot
r2_data["Label"] = r2_data["R2"].map(lambda x: f"{x:.4f}")

# Bar plot comparing r2 performance on training vs testing
training_testing_plot = (
    ggplot(r2_data, aes(
        x="Dataset",
        y="R2",
        fill="Dataset"
    ))
    + geom_col(width=0.5)
    + geom_text(
        aes(label="Label"),
        va="bottom",
        nudge_y=0.015
    )
    + scale_y_continuous(limits=(0, 1.05))
    + labs(
        title="Training vs. Testing Performance",
        x="Dataset",
        y="R² Score"
    )
    + theme_minimal()
)

# Save and display plot
training_testing_plot.save("generalization_gap.png", dpi=300, width=7, height=5)
training_testing_plot.show()

# Summarize prediction errors and average prices by actual price range
def analyze_errors(name, actual, predicted):
    data = pd.DataFrame({
        "Actual": actual.to_numpy(),
        "Predicted": predicted
    })
    
    # Dataset of Absolute Error (absolute value residual)
    data["Absolute_Error"] = abs(
        data["Actual"] - data["Predicted"]
    )
    # Dataset of Different Price Ranges
    data["Price_Range"] = pd.cut(
        data["Actual"],
        bins=[0, 300000, 600000, 1000000, np.inf],
        labels=[
            "Under $300K",
            "$300K-$600K",
            "$600K-$1M",
            "Over $1M"
        ]
    )
    
    # Separate by group and calculate
    summary = data.groupby(
        "Price_Range", observed=True
    ).agg(
        Houses=("Actual", "count"),
        MAE=("Absolute_Error", "mean"),
        Average_Actual=("Actual", "mean"),
        Average_Predicted=("Predicted", "mean")
    ).reset_index()
    
    summary["Model"] = name
    
    return summary

# Compute error analyzes of baseline model and tuned model
error_comparison = pd.concat([
    analyze_errors("Baseline", y_test, baseline_predictions),
    analyze_errors("ZIP-Enhanced", y_test_zip, zip_predictions),
    analyze_errors("Tuned", y_test_zip, tuned_predictions)
], ignore_index=True)

error_comparison["Model"] = pd.Categorical(
    error_comparison["Model"],
    categories=["Baseline", "ZIP-Enhanced", "Tuned"],
    ordered=True
)

print("\nERROR ANALYSIS BY PRICE RANGE")
print(error_comparison.round(2).to_string(index=False))

# Bar plot comparing Baseline model vs Tuned model prediction error
prediction_error_plot = (
    ggplot(error_comparison, aes(
        x="Price_Range",
        y="MAE",
        fill="Model"
    ))
    + geom_col(position="dodge", width=0.7)
    + scale_y_continuous(labels=label_dollar())
    + labs(
        title="Prediction Error by Housing Price Range",
        x="Housing Price Range",
        y="Mean Absolute Error",
        fill="Model"
    )
    + theme_minimal()
)

# Save and display plot
prediction_error_plot.save("price_range_comparison.png", dpi=300, width=9, height=5)
prediction_error_plot.show()


# Dataset containing features used to predict house prices.
# feature_importances_ measures how much each feature contributes to the tuned random forest model's predictions.
importance_data = pd.DataFrame({
    "Feature": X_train_zip.columns,
    "Importance": tuned_model.feature_importances_
})

# Get the top 10 features
importance_data = importance_data.nlargest(10, "Importance")

print("\nTOP 10 FEATURES")

feature_importance_plot = (
    ggplot(importance_data, aes(
        x="reorder(Feature, Importance)",
        y="Importance"
    ))
    + geom_col(fill="blue")
    + coord_flip()
    + labs(
        title="Top 10 Most Important Housing Features",
        x="Housing Features",
        y="Feature Importance"
    )
    + theme_minimal()
)

# Save and display plot
feature_importance_plot.save("feature_importance.png", dpi=300, width=8, height=6)
feature_importance_plot.show()
