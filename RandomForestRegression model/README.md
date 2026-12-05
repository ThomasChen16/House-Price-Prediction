# Phase 3 — Random Forest Regression

## Project Overview

This project implements Random Forest Regression to predict housing prices in King County, Washington. Model development includes baseline evaluation, feature engineering using one-hot encoded ZIP codes, hyperparameter tuning, and performance analysis.

## Installation

Create and activate a virtual environment before installing the project dependencies:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

Install the required Python libraries:

`pip install -r requirements.txt`

## Execution Order

1. `01_baseline_random_forest.py` — Trains and evaluates the baseline Random Forest model using the original 45 features.
2. `02_feature_engineering.py` — Compares the original model with the model incorporating ZIP-code features.
3. `03_hyperparameter_tuning.py` — Performs hyperparameter optimization using RandomizedSearchCV and five-fold cross-validation.
4. `04_final_model_visualization.py` — Trains the final model, calculates evaluation metrics, and generates visualizations.

## Dataset

- Training observations: 3,638
- Testing observations: 910
- Original input features: 45
- Expanded input features: 118
- Target variable: Housing price

## Final Model Performance

| Metric | Result |
|---|---:|
| MAE | $110,000.09 |
| MSE | 43.88 billion USD² |
| RMSE | $209,469.91 |
| R² | 0.6696 |

## Visualizations

The generated figures include model performance comparisons, actual versus predicted housing prices, training and testing performance, prediction errors by price range, and feature importance.