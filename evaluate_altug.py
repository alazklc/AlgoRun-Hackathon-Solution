import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import TargetEncoder
import warnings
import os

# Suppress warnings
warnings.filterwarnings('ignore')

def load_data():
    print("Loading data...")
    # Standardize missing values as NaNs during load
    train = pd.read_csv('data/train.csv', sep='|', low_memory=False)
    test = pd.read_csv('data/test.csv', sep='|', low_memory=False)
    price = pd.read_csv('data/price.csv', sep='|', low_memory=False)
    promotion = pd.read_csv('data/promotion.csv', sep='|', low_memory=False)
    product_groups = pd.read_csv('data/product_groups.csv', sep='|', low_memory=False)
    submission = pd.read_csv('data/sample_submission.csv', sep='|', low_memory=False)
    
    print("Data loaded successfully.")
    return train, test, price, promotion, product_groups, submission

def create_history_features(train, df):
    """
    Calculates historical average sales to give the model context.
    """
    print("Generating historical sales features (Altug style)...")
    
    # 1. Product-Channel Average (The most specific baseline)
    prod_chan_avg = train.groupby(['product_id', 'channel_type'])['sales_quantity_sum'].mean().reset_index()
    prod_chan_avg.columns = ['product_id', 'channel_type', 'avg_sales_prod_chan']
    
    # 2. Product Average (General popularity of the product)
    prod_avg = train.groupby('product_id')['sales_quantity_sum'].mean().reset_index()
    prod_avg.columns = ['product_id', 'avg_sales_prod']
    
    # 3. Channel Average (General volume of the channel)
    chan_avg = train.groupby('channel_type')['sales_quantity_sum'].mean().reset_index()
    chan_avg.columns = ['channel_type', 'avg_sales_chan']
    
    # Merge these features into the main dataframe
    df = df.merge(prod_chan_avg, on=['product_id', 'channel_type'], how='left')
    df = df.merge(prod_avg, on='product_id', how='left')
    df = df.merge(chan_avg, on='channel_type', how='left')
    
    # Fill new products (missing history) with global average
    global_mean = train['sales_quantity_sum'].mean()
    df['avg_sales_prod_chan'] = df['avg_sales_prod_chan'].fillna(global_mean)
    df['avg_sales_prod'] = df['avg_sales_prod'].fillna(global_mean)
    df['avg_sales_chan'] = df['avg_sales_chan'].fillna(global_mean)
    
    return df

def preprocess_data(train, test, price, promotion, product_groups):
    print("Preprocessing data...")

    # 1. Date Conversion
    train['date'] = pd.to_datetime(train['date'])
    test['date'] = pd.to_datetime(test['date'])
    price['date'] = pd.to_datetime(price['date'])
    promotion['date'] = pd.to_datetime(promotion['date'])

    # 2. Hierarchy Rename
    if 'product_agg_level' in product_groups.columns:
        product_groups = product_groups.rename(columns={'product_agg_level': 'product_id'})

    # 3. Combine
    train['is_train'] = 1
    test['is_train'] = 0
    target_col = 'sales_quantity_sum'
    test[target_col] = np.nan
    
    cols = [c for c in train.columns if c in test.columns or c == target_col or c == 'is_train']
    df = pd.concat([train[cols], test], axis=0, ignore_index=True)
    
    # 4. Merge External Data
    df = df.merge(product_groups, on='product_id', how='left')
    df = df.merge(price, on=['product_id', 'channel_type', 'date'], how='left')
    df = df.merge(promotion, on=['product_id', 'channel_type', 'date'], how='left')

    # 5. Feature Engineering (Date)
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['week_of_year'] = df['date'].dt.isocalendar().week.astype(int)
    
    # Fill Nans for Price/Promo
    df['price_with_tax'] = df.groupby(['product_id', 'channel_type'])['price_with_tax'].ffill().bfill()
    
    if df['promo_type'].dtype == 'object':
        df['promo_type'] = df['promo_type'].fillna('No Promo')
    else:
        df['promo_type'] = df['promo_type'].fillna(0)

    # 6. Add Historical Features (CRITICAL STEP)
    df = create_history_features(train, df)

    # 7. Categorical Encoding
    categorical_cols = [
        'channel_type', 'product_hierarchy_1', 'product_hierarchy_2', 
        'product_hierarchy_3', 'product_hierarchy_4', 'brand_code', 'promo_type'
    ]
    
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).astype('category')

    return df

def evaluate_model(df):
    print("Training model (Simulating Altug with HistGradientBoosting)...")
    
    target_col = 'sales_quantity_sum'
    drop_cols = ['is_train', 'date', target_col]
    
    train_df = df[df['is_train'] == 1].copy().sort_values('date')
    
    features = [c for c in train_df.columns if c not in drop_cols]
    print(f"Features used: {features}")
    
    # Validation Split (Last 8 weeks)
    unique_dates = train_df['date'].sort_values().unique()
    val_start_date = unique_dates[-8] 
    
    X_train = train_df[train_df['date'] < val_start_date][features]
    y_train = np.log1p(train_df[train_df['date'] < val_start_date][target_col])
    
    X_val = train_df[train_df['date'] >= val_start_date][features]
    y_val = np.log1p(train_df[train_df['date'] >= val_start_date][target_col])
    
    print(f"Training on {len(X_train)} rows, validating on {len(X_val)} rows")
    
    # Use Target Encoding for high cardinality (Altug used native LGBM support, we use TE + HGBR)
    high_card_cols = ['product_id', 'brand_code', 'product_hierarchy_3', 'product_hierarchy_4']
    high_card_cols = [c for c in high_card_cols if c in X_train.columns]
    
    enc = TargetEncoder(smooth="auto", random_state=42)
    X_train[high_card_cols] = enc.fit_transform(X_train[high_card_cols], y_train)
    X_val[high_card_cols] = enc.transform(X_val[high_card_cols])
    
    model = HistGradientBoostingRegressor(
        loss='squared_error',
        max_iter=500,
        learning_rate=0.05,
        max_depth=10,  # Similar to num_leaves=63
        categorical_features='from_dtype',
        random_state=42,
        verbose=1
    )
    
    model.fit(X_train, y_train)
    
    val_pred = model.predict(X_val)
    rmsle = np.sqrt(mean_squared_error(y_val, val_pred))
    
    print("-" * 30)
    print(f"ALTUG SOLUTION ESTIMATED RMSLE: {rmsle:.5f}")
    print("-" * 30)

def main():
    train, test, price, promotion, product_groups, submission = load_data()
    df = preprocess_data(train, test, price, promotion, product_groups)
    evaluate_model(df)

if __name__ == "__main__":
    main()
