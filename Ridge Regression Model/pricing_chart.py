# .\.venv\Scripts\Activate.ps1
# python .\pricing_chart.py 

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

'''
Phase 2: Data Cleaning and Visualization
This script performs data cleaning, generates diagnostic charts, and prepares the dataset for modeling. It includes:
1. Loading the dataset and performing initial diagnostics.  
2. Cleaning the dataset by removing invalid and extreme price values.
3. Generating diagnostic charts to visualize price distributions, outliers, and feature correlations.
4. Feature engineering and preparing the training and testing datasets for modeling, including imputation, scaling, and encoding.
5. Saving the generated diagnostic charts as a high-resolution PNG file.
'''

# ==========================================
# 1. LOAD DATASET & INITIAL DIAGNOSTICS
# ==========================================
df = pd.read_csv('modified_data.csv')

print(f'Original Dataset Shape: {df.shape}')
print(f'Missing (NaN) Values: {df.isnull().sum().sum()}')
print(f'Exact Duplicate Rows: {df.duplicated().sum()}')
print(f"Zero-Price Rows: {(df['price'] == 0).sum()}")
print(
    'Zero Bedroom/Bathroom Rows:'
    f" {((df['bedrooms'] == 0) | (df['bathrooms'] == 0)).sum()}"
)

# ==========================================
# 2. DATA CLEANING (FOR VISUALIZATION & MODELING)
# ==========================================
# Remove invalid $0 prices (49 rows) and extreme recording errors (3 rows: $7.8K, $12.9M, $26.6M)
df_clean = df[(df['price'] > 50000) & (df['price'] < 10000000)].copy()

print(
    f'\nCleaned Dataset Shape: {df_clean.shape} (Removed'
    f' {len(df) - len(df_clean)} rows)'
)
print(
    f"Cleaned Price Range: ${df_clean['price'].min():,.2f} to"
    f" ${df_clean['price'].max():,.2f}"
)
print(
    f"Raw Price Skewness: {df['price'].skew():.2f} -> Cleaned Price Skewness:"
    f" {df_clean['price'].skew():.2f} -> Log(Price) Skewness:"
    f" {np.log1p(df_clean['price']).skew():.2f}"
)

# ==========================================
# 3. GENERATE PHASE 2 DIAGNOSTIC CHARTS
# ==========================================
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# Plot 1: Raw price distribution (showing extreme right skew)
sns.histplot(df['price'] / 1e6, bins=50, ax=axes[0, 0], color='#d9534f')
axes[0, 0].set_title(
    f"Raw Sale Price Distribution (Skewness = {df['price'].skew():.2f})"
)
axes[0, 0].set_xlabel('Price ($ Millions)')
axes[0, 0].set_ylabel('Count')

# Plot 2: Cleaned & Log-Transformed price distribution
log_price = np.log1p(df_clean['price'])
sns.histplot(log_price, bins=40, kde=True, ax=axes[0, 1], color='#2b5c8f')
axes[0, 1].set_title(
    f'Cleaned Log(Price) Distribution (Skewness = {log_price.skew():.2f})'
)
axes[0, 1].set_xlabel('Log(Price)')
axes[0, 1].set_ylabel('Count')

# Plot 3: sqft_living vs price (highlighting the 2 extreme upper outliers)
nonzero_df = df[df['price'] > 0]
axes[1, 0].scatter(
    nonzero_df['sqft_living'],
    nonzero_df['price'] / 1e6,
    alpha=0.4,
    s=15,
    color='#555555',
)
outliers = df[df['price'] > 10000000]
axes[1, 0].scatter(
    outliers['sqft_living'],
    outliers['price'] / 1e6,
    color='red',
    s=60,
    label='Extreme Outliers ($12.9M, $26.6M)',
)
axes[1, 0].set_title('Living Area vs. Raw Price (Outlier Detection)')
axes[1, 0].set_xlabel('Living Area (sq ft)')
axes[1, 0].set_ylabel('Price ($ Millions)')
axes[1, 0].legend()

# Plot 4: Top numerical feature correlations with cleaned price
num_cols = [
    'price',
    'sqft_living',
    'sqft_above',
    'bathrooms',
    'view',
    'sqft_basement',
    'bedrooms',
    'floors',
    'waterfront',
    'condition',
    'yr_built',
]
corr = df_clean[num_cols].corr()['price'].drop('price').sort_values()
corr.plot(kind='barh', ax=axes[1, 1], color='#2b5c8f')
axes[1, 1].set_title('Feature Correlation with Cleaned Price')
axes[1, 1].set_xlabel('Pearson Correlation (r)')

plt.tight_layout()
plt.savefig('phase2_diagnostics.png', dpi=300)
plt.show()  # Displays chart window in VS Code
print("\nSaved high-resolution chart to 'phase2_diagnostics.png'")

# ==========================================
# 4. FEATURE ENGINEERING & TRAIN/TEST PREP
# ==========================================
df_clean['house_age'] = 2014 - df_clean['yr_built']
df_clean['is_renovated'] = (df_clean['yr_renovated'] > 0).astype(int)
df_clean['has_basement'] = (df_clean['sqft_basement'] > 0).astype(int)

# Group rare cities (< 10 listings) into 'Other' to avoid sparse one-hot columns
city_counts = df_clean['city'].value_counts()
rare_cities = city_counts[city_counts < 10].index
df_clean['city_grouped'] = df_clean['city'].replace(rare_cities, 'Other')

# Drop target-leaking, redundant, and high-cardinality identifier columns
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
X = df_clean.drop(columns=drop_cols)
y = df_clean['price']

# 80/20 Train/Test Split BEFORE fitting imputers, scalers, or encoders
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Impute invalid 0 bedrooms/bathrooms using training-set medians
for col in ['bedrooms', 'bathrooms']:
  med = X_train.loc[X_train[col] > 0, col].median()
  X_train[col] = X_train[col].replace(0, med)
  X_test[col] = X_test[col].replace(0, med)

# Log-transform right-skewed area predictors
skewed_cols = ['sqft_living', 'sqft_lot', 'sqft_basement']
for col in skewed_cols:
  X_train[col] = np.log1p(X_train[col])
  X_test[col] = np.log1p(X_test[col])

# Scale numerical features and One-Hot Encode grouped city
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

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Log-transformed target for linear/distance models in Phase 3
y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

print(f'Processed Training Matrix Shape: {X_train_processed.shape}')
print(f'Processed Testing Matrix Shape:  {X_test_processed.shape}')