
# AlgoRun Hackathon Solution - 3rd Place 🥉

This repository contains the source code for our team's 3rd place solution in the AlgoRun Hackathon.

## Project Overview

The goal of this project was to predict weekly sales quantities for various products across different sales channels for the **AlgoRun Hackathon**. Our team's solution utilizes a robust feature engineering pipeline and an ensemble of machine learning models to accurately forecast future demand.

## Methodology

### 1. Data Preprocessing (`preprocess.py`)
- **Data Cleaning**: Handling missing values, standardizing date formats, and merging external datasets (price, promotion, product hierarchy).
- **Optimization**: Converting data types to reduce memory usage (e.g., `float64` to `float32`).

### 2. Feature Engineering (`feature_engineering.py`)
Our team implemented a comprehensive set of features to capture temporal dependencies and price sensitivities:
- **Lag Features**: Historical sales data shifted by various weeks (8, 9, 10, 11, 12, etc.) to capture trends.
- **Rolling Statistics**: Rolling mean and standard deviation of sales over different windows (4, 8, 12 weeks).
- **Price Features**:
    - Relative Price: Current price divided by rolling mean price.
    - Price Changes: Percentage change in price from previous periods.
    - Global Relative Price: Price compared to the global average for that product.
- **Interaction Features**: Combinations of Product and Channel to capture specific item-location dynamics.
- **Global Averages**: Aggregated sales statistics used to impute missing information and provide high-level context.

### 3. Modeling (`train_model.py` & `train_ensemble.py`)
Our final solution leverages an ensemble approach:
- **Models**: We used `HistGradientBoostingRegressor` (similar to LightGBM), `RandomForestRegressor`, and `ExtraTreesRegressor`.
- **Ensemble Strategy**: A weighted average of multiple model configurations ("Default", "Conservative", and "Aggressive") based on their validation RMSLE scores.
- **Target Transformation**: `log1p` transformation was applied to the target variable (`sales_quantity_sum`) to optimize for the RMSLE metric.
- **Recursive Prediction**: For long-horizon forecasting, we employed a recursive strategy where predictions for earlier weeks are used as inputs (lags) for subsequent weeks.

## File Structure

- `preprocess.py`: Initial data loading and cleaning.
- `feature_engineering.py`: Creation of lag, rolling, and interaction features.
- `train_model.py`: Training the main ensemble model and generating submission.
- `train_ensemble.py`: Alternative training script with recursive forecasting.
- `validate_model.py`: Script for local validation and hyperparameter tuning.

## How to Run

1.  **Install Dependencies**:
    ```bash
    pip install pandas numpy scikit-learn
    ```

2.  **Prepare Data**:
    Place the competition data files (`train.csv`, `test.csv`, `price.csv`, etc.) in a `data/` directory.

3.  **Run Pipeline**:
    ```bash
    # 1. Preprocess raw data
    python preprocess.py

    # 2. Generate features
    python feature_engineering.py

    # 3. Train models and predict
    python train_model.py
    ```

## Results

Our team secured **3rd place** in the competition, demonstrating the effectiveness of our feature engineering and ensemble modeling approach.
