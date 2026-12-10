import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Ridge Regression with 5-Fold Cross-Validation for Hyperparameter Tuning
# This script implements Ridge Regression to predict house prices using the cleaned dataset. 
'''
 It includes:
1. Loading the cleaned dataset and performing feature engineering.
2. Preprocessing the features, including imputation, scaling, and encoding.
3. Splitting the dataset into training and testing sets.
4. Performing Ridge Regression with 5-Fold Cross-Validation to tune the regularization parameter
5. Evaluating the model's performance on both log-transformed and back-transformed price scales.
'''

# NOTES: Fix checked/marked thing


# ==========================================
# 1. PHASE 2 PREPROCESSING PIPELINE
# ==========================================
df = pd.read_csv('modified_data.csv')
df = df[(df['price'] > 50000) & (df['price'] < 10000000)].copy()

df['house_age'] = 2014 - df['yr_built']
df['is_renovated'] = (df['yr_renovated'] > 0).astype(int)
df['has_basement'] = (df['sqft_basement'] > 0).astype(int)

city_counts = df['city'].value_counts()
rare_cities = city_counts[city_counts < 10].index
df['city_grouped'] = df['city'].replace(rare_cities, 'Other')

drop_cols = [
    'price',
    'price_per_sqft',
    'street',
    'date',
    'statezip',
    'city',
    'sqft_above',
    'yr_built',
    'yr_renovated',
]
X = df.drop(columns=drop_cols)
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

for col in ['bedrooms', 'bathrooms']:
  med = X_train.loc[X_train[col] > 0, col].median()
  X_train[col] = X_train[col].replace(0, med)
  X_test[col] = X_test[col].replace(0, med)

skewed_cols = ['sqft_living', 'sqft_lot', 'sqft_basement']
for col in skewed_cols:
  X_train[col] = np.log1p(X_train[col])
  X_test[col] = np.log1p(X_test[col])

num_features = [c for c in X_train.columns if c != 'city_grouped']
cat_features = ['city_grouped']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_features),
        (
            'cat',
            OneHotEncoder(drop='first', handle_unknown='ignore'),
            cat_features,
        ),
    ]
)

X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# ==========================================
# 2. RIDGE REGRESSION & 5-FOLD CV TUNING
# ==========================================
alphas = np.logspace(-3, 3, 50)
cv = KFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    Ridge(),
    param_grid={'alpha': alphas},
    cv=cv,
    scoring='neg_mean_squared_error',
    return_train_score=True,
)
grid.fit(X_train_proc, y_train_log)

best_ridge = grid.best_estimator_
best_alpha = grid.best_params_['alpha']
print(f'Optimal Ridge Alpha (5-Fold CV): {best_alpha:.4f}')

# Predictions on log scale and back-transformed USD scale
y_pred_log_train = best_ridge.predict(X_train_proc)
y_pred_log_test = best_ridge.predict(X_test_proc)
y_pred_usd_train = np.expm1(y_pred_log_train)
y_pred_usd_test = np.expm1(y_pred_log_test)


def print_metrics(label, y_true, y_pred, is_usd=True):
  mae = mean_absolute_error(y_true, y_pred)
  mse = mean_squared_error(y_true, y_pred)
  rmse = np.sqrt(mse)
  r2 = r2_score(y_true, y_pred)
  if is_usd:
    print(
        f'{label:<32} | MAE: ${mae:,.2f} | MSE: {mse:,.2e} | RMSE: ${rmse:,.2f}'
        f' | R2: {r2:.4f}'
    )
  else:
    print(
        f'{label:<32} | MAE: {mae:.4f}    | MSE: {mse:.4f}    | RMSE:'
        f' {rmse:.4f}    | R2: {r2:.4f}'
    )


print('\n--- RIDGE REGRESSION EVALUATION RESULTS ---')
print_metrics('Test Set (Log Scale)', y_test_log, y_pred_log_test, is_usd=False)
print_metrics(
    'Train Set (Back-Transformed USD)', y_train, y_pred_usd_train, is_usd=True
)
print_metrics(
    'Test Set (Back-Transformed USD)', y_test, y_pred_usd_test, is_usd=True
)

# ==========================================
# 3. FEATURE COEFFICIENTS & VISUALIZATIONS
# ==========================================
cat_names = preprocessor.named_transformers_['cat'].get_feature_names_out(
    cat_features
)
all_feature_names = num_features + list(cat_names)
coefs = pd.Series(best_ridge.coef_, index=all_feature_names)

print('\n--- TOP 10 LARGEST POSITIVE COEFFICIENTS ---')
print(coefs.sort_values(ascending=False).head(10).round(4))

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# Plot 1: 5-Fold CV Tuning Curve
mean_test_rmse = np.sqrt(-grid.cv_results_['mean_test_score'])
mean_train_rmse = np.sqrt(-grid.cv_results_['mean_train_score'])
axes[0, 0].semilogx(
    alphas,
    mean_train_rmse,
    label='Train RMSE (5-Fold CV)',
    color='#555555',
    linestyle='--',
)
axes[0, 0].semilogx(
    alphas,
    mean_test_rmse,
    label='Validation RMSE (5-Fold CV)',
    color='#2b5c8f',
    linewidth=2,
)
axes[0, 0].axvline(
    best_alpha,
    color='#d9534f',
    linestyle=':',
    linewidth=1.8,
    label=f'Best alpha = {best_alpha:.4f}',
)
axes[0, 0].set_title('Ridge Hyperparameter Tuning (5-Fold Cross-Validation)')
axes[0, 0].set_xlabel('Regularization Strength (alpha, log scale)')
axes[0, 0].set_ylabel('RMSE on Log(Price)')
axes[0, 0].legend()

# Plot 2: Actual vs Predicted Prices (USD)
axes[0, 1].scatter(
    y_test / 1e6, y_pred_usd_test / 1e6, alpha=0.45, s=18, color='#2b5c8f'
)
max_val = max(y_test.max(), y_pred_usd_test.max()) / 1e6
axes[0, 1].plot(
    [0, max_val],
    [0, max_val],
    color='#d9534f',
    linestyle='--',
    linewidth=1.8,
    label='Ideal Prediction (y = x)',
)
axes[0, 1].set_title('Actual vs. Predicted Sale Price (Test Set)')
axes[0, 1].set_xlabel('Actual Price ($ Millions)')
axes[0, 1].set_ylabel('Predicted Price ($ Millions)')
axes[0, 1].legend()

# Plot 3: Residual Plot on Log(Price) Scale
residuals_log = y_test_log - y_pred_log_test
axes[1, 0].scatter(
    y_pred_log_test, residuals_log, alpha=0.45, s=18, color='#2b5c8f'
)
axes[1, 0].axhline(0, color='#d9534f', linestyle='--', linewidth=1.8)
axes[1, 0].set_title('Residuals vs. Predicted Log(Price) (Test Set)')
axes[1, 0].set_xlabel('Predicted Log(Price)')
axes[1, 0].set_ylabel('Residual (Actual - Predicted)')

# Plot 4: Top 12 Most Influential Ridge Coefficients
top_coefs = coefs.reindex(
    coefs.abs().sort_values(ascending=False).head(12).index
).sort_values()
colors = ['#d9534f' if c < 0 else '#2b5c8f' for c in top_coefs]
top_coefs.plot(kind='barh', ax=axes[1, 1], color=colors)
axes[1, 1].axvline(0, color='black', linewidth=0.8)
axes[1, 1].set_title('Top 12 Feature Coefficients (Log-Price Ridge)')
axes[1, 1].set_xlabel('Standardized / Dummy Coefficient Weight')

plt.tight_layout()
plt.savefig('phase3_ridge_results.png', dpi=300)
plt.show()
print("\nSaved figure to 'phase3_ridge_results.png'")