# SVR House Price Prediction

This project trains and evaluates a Support Vector Regression (SVR) model to predict house prices from `modified_data.csv`.

## Requirements

- Python 3.10 or later
- The included `modified_data.csv`
- A graphical desktop session to show plot windows (optional; PNG files are saved regardless)

The dataset must include the target column `price` and the feature columns used by the script, including `sqft_living`, `sqft_lot`, `sqft_above`, `sqft_basement`, `yr_built`, and `yr_renovated`.

## Setup

Open a terminal in this project folder and create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install pandas numpy scikit-learn matplotlib scipy
```

If creating the virtual environment reports that `venv` or `ensurepip` is missing, install the Python venv package for your Linux distribution. On Debian or Ubuntu:

```bash
sudo apt install python3-venv
```

In VS Code, choose the project interpreter at `.venv/bin/python` using **Python: Select Interpreter** from the Command Palette.

## Run

From the project folder, with the virtual environment active:

```bash
python svr_house_price.py
```

The search performs 40 randomized hyperparameter configurations with 5-fold cross-validation, then fits and evaluates the selected model. It can take a while to finish. The script prints the selected parameters, cross-validation results, and train/test metrics in the terminal.

The script opens the diagnostic figures in separate plot windows. Close each window to continue to the next figure. If no plot window appears (for example, in a headless environment), the image files are still saved and can be opened from VS Code's Explorer.

For later runs, activate the environment again before running the script:

```bash
source .venv/bin/activate
python svr_house_price.py
```

## Generated Results

The script creates `svr_outputs/` if it does not exist and writes:

- `svr_metrics.csv` - training and test MAE, MSE, RMSE, R², adjusted R², and MAPE.
- `kernel_comparison.csv` - cross-validation MAE summary for the linear and RBF kernels.
- `svr_diagnostics.png` - test predictions versus actual prices, residual plots, residual distribution, and tuning sensitivity.
- `svr_permutation_importance.png` - the features whose shuffling most increases test-set RMSE.

The console also reports the 5-fold cross-validation R² and the best cross-validation MAE from the randomized search.

## Data Processing Notes

The script removes duplicate rows, rows with missing or non-positive target prices, and prices above the dataset's 99.5th percentile. It engineers house-age, renovation, and basement indicators; log-transforms selected size features; and excludes `price_per_sqft` to avoid target leakage, along with raw `date` and `street` columns.

The outlier threshold is currently calculated before the train/test split, so it uses information from the full dataset. Results apply to the filtered dataset, and this should be disclosed when presenting the evaluation.
