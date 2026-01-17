import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import TargetEncoder
from sklearn.metrics import mean_squared_error
import warnings

warnings.filterwarnings('ignore')

def get_lags(df, lags, col='sales_quantity_sum'):
    for lag in lags:
        df[f'lag_{lag}'] = df.groupby(['product_id', 'channel_type'])[col].shift(lag)
    return df

def main():
    print("Loading data for validation...")
    train = pd.read_csv('data/train.csv', sep='|', parse_dates=['date'])
    price = pd.read_csv('data/price.csv', sep='|', parse_dates=['date'])
    promotion = pd.read_csv('data/promotion.csv', sep='|', parse_dates=['date'])
    product_groups = pd.read_csv('data/product_groups.csv', sep='|')
    
    if 'product_agg_level' in product_groups.columns:
        product_groups = product_groups.rename(columns={'product_agg_level': 'product_id'})
        
    # Setup for validation
    # We will use the last 8 weeks of TRAIN as our validation set
    max_date = train['date'].max()
    val_start_date = max_date - pd.Timedelta(weeks=8)
    
    print(f"Validation Start Date: {val_start_date}")
    
    # We need enough history for lags.
    # Let's use the full train dataset.
    df = train.copy()
    df['is_train'] = 1 # All are technically train, but we split later
    
    # Merge external
    df = df.merge(product_groups, on='product_id', how='left')
    df = df.merge(price, on=['product_id', 'channel_type', 'date'], how='left')
    df = df.merge(promotion, on=['product_id', 'channel_type', 'date'], how='left')
    
    df['price_with_tax'] = df.groupby(['product_id', 'channel_type'])['price_with_tax'].ffill().bfill()
    df['promo_type'] = df['promo_type'].fillna('No Promo')
    
    # Date features
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['week'] = df['date'].dt.isocalendar().week.astype(int)
    df['quarter'] = df['date'].dt.quarter
    
    df = df.sort_values(['product_id', 'channel_type', 'date']).reset_index(drop=True)
    
    # === FEATURES ===
    print("Generating features...")
    
    # Price Features
    grp_price = df.groupby(['product_id', 'channel_type'])['price_with_tax']
    df['price_roll_mean_12'] = grp_price.transform(lambda x: x.rolling(12, min_periods=1).mean())
    df['price_relative'] = df['price_with_tax'] / df['price_roll_mean_12']
    df['price_pct_change'] = grp_price.pct_change().fillna(0)
    
    global_price_map = df.groupby('product_id')['price_with_tax'].mean()
    df['price_global_avg'] = df['product_id'].map(global_price_map)
    df['price_ratio_global'] = df['price_with_tax'] / df['price_global_avg']
    
    # Global Averages (Altug) - Calculated on Pre-Validation Train only!
    train_mask = df['date'] < val_start_date
    
    prod_chan_avg = df[train_mask].groupby(['product_id', 'channel_type'])['sales_quantity_sum'].mean().reset_index()
    prod_chan_avg.columns = ['product_id', 'channel_type', 'global_avg_sales_prod_chan']
    df = df.merge(prod_chan_avg, on=['product_id', 'channel_type'], how='left')
    
    prod_avg = df[train_mask].groupby('product_id')['sales_quantity_sum'].mean().reset_index()
    prod_avg.columns = ['product_id', 'global_avg_sales_prod']
    df = df.merge(prod_avg, on='product_id', how='left')
    
    chan_avg = df[train_mask].groupby('channel_type')['sales_quantity_sum'].mean().reset_index()
    chan_avg.columns = ['channel_type', 'global_avg_sales_chan']
    df = df.merge(chan_avg, on='channel_type', how='left')
    
    global_mean = df[train_mask]['sales_quantity_sum'].mean()
    df['global_avg_sales_prod_chan'] = df['global_avg_sales_prod_chan'].fillna(global_mean)
    df['global_avg_sales_prod'] = df['global_avg_sales_prod'].fillna(global_mean)
    df['global_avg_sales_chan'] = df['global_avg_sales_chan'].fillna(global_mean)
    
    # Interactions
    df['prod_channel'] = df['product_id'].astype(str) + '_' + df['channel_type'].astype(str)
    if 'brand_code' in df.columns:
        df['brand_channel'] = df['brand_code'].astype(str) + '_' + df['channel_type'].astype(str)
        
    # Initial Lags
    print("Generating initial lags...")
    lags = [1, 2, 3, 4, 8, 12]
    df['eval_set'] = df['sales_quantity_sum']
    
    # For validation, we need to be careful.
    # The 'eval_set' for the validation period should be NaN initially to simulate test!
    # Otherwise get_lags will pick up the actual future values.
    
    df.loc[df['date'] >= val_start_date, 'eval_set'] = np.nan
    
    # Now generate lags. For validation rows, lag_1 will be NaN initially (except first week)
    # Actually, get_lags uses shift.
    # If we shift, lag_1 for the first validation week comes from the last training week (which is valid).
    # Lag_1 for the second validation week comes from the first validation week (which is NaN).
    # This is exactly what we want for recursion!
    
    df = get_lags(df, lags, col='eval_set')
    
    df['rolling_mean_recent'] = df[['lag_1', 'lag_2', 'lag_3', 'lag_4']].mean(axis=1)
    df['rolling_std_recent'] = df[['lag_1', 'lag_2', 'lag_3', 'lag_4']].std(axis=1)
    
    # === TRAINING ===
    print("Training Recursive Model...")
    
    features = [col for col in df.columns if col.startswith('lag_') or col.startswith('rolling_') or col in 
                ['price_with_tax', 'price_relative', 'price_pct_change', 'price_ratio_global',
                 'global_avg_sales_prod_chan', 'global_avg_sales_prod', 'global_avg_sales_chan',
                 'year', 'month', 'week', 'quarter', 'store_count_max', 'stock_days',
                 'product_id', 'brand_code', 'product_hierarchy_3', 'product_hierarchy_4', 
                 'prod_channel', 'brand_channel']]
                 
    X_train = df[train_mask][features].copy()
    y_train = np.log1p(df[train_mask]['sales_quantity_sum'])
    
    X_val = df[~train_mask][features].copy()
    y_val_actual = np.log1p(df[~train_mask]['sales_quantity_sum'])
    
    # Target Encoding
    high_card_cols = ['product_id', 'brand_code', 'product_hierarchy_3', 'product_hierarchy_4', 'prod_channel', 'brand_channel']
    high_card_cols = [c for c in high_card_cols if c in X_train.columns]
    
    enc = TargetEncoder(smooth="auto", random_state=42)
    X_train[high_card_cols] = enc.fit_transform(X_train[high_card_cols], y_train)
    
    model = HistGradientBoostingRegressor(
        loss='squared_error',
        max_iter=500,
        learning_rate=0.1,
        max_depth=8,
        categorical_features='from_dtype',
        random_state=42,
        verbose=0
    )
    
    model.fit(X_train, y_train)
    
    # === RECURSIVE VALIDATION ===
    print("Starting Recursive Validation...")
    
    val_dates = sorted(df[~train_mask]['date'].unique())
    
    # We need to update df in-place for recursion to work
    
    for current_date in val_dates:
        # print(f"Predicting for {current_date}...")
        current_mask = (df['date'] == current_date)
        
        # 1. Update Lags
        for lag in lags:
            prev_date = pd.Timestamp(current_date) - pd.Timedelta(weeks=lag)
            prev_vals = df.loc[df['date'] == prev_date, ['product_id', 'channel_type', 'eval_set']]
            lookup = dict(zip(zip(prev_vals['product_id'], prev_vals['channel_type']), prev_vals['eval_set']))
            current_idx = zip(df.loc[current_mask, 'product_id'], df.loc[current_mask, 'channel_type'])
            new_lags = [lookup.get(k, np.nan) for k in current_idx]
            df.loc[current_mask, f'lag_{lag}'] = new_lags
            
        # 2. Update Rolling
        df.loc[current_mask, 'rolling_mean_recent'] = df.loc[current_mask, ['lag_1', 'lag_2', 'lag_3', 'lag_4']].mean(axis=1)
        df.loc[current_mask, 'rolling_std_recent'] = df.loc[current_mask, ['lag_1', 'lag_2', 'lag_3', 'lag_4']].std(axis=1)
        
        # 3. Predict
        X_test = df.loc[current_mask, features].copy()
        X_test[high_card_cols] = enc.transform(X_test[high_card_cols])
        
        preds_log = model.predict(X_test)
        preds = np.expm1(preds_log)
        preds = np.maximum(preds, 0)
        
        # 4. Update eval_set
        df.loc[current_mask, 'eval_set'] = preds
        
    # Calculate RMSLE
    # We need to compare log predictions vs log actuals
    # eval_set contains predictions for validation period
    
    val_preds = df.loc[~train_mask, 'eval_set']
    val_actuals = df.loc[~train_mask, 'sales_quantity_sum']
    
    # RMSLE = RMSE of log(1+y)
    val_preds_log = np.log1p(val_preds)
    val_actuals_log = np.log1p(val_actuals)
    
    rmsle = np.sqrt(mean_squared_error(val_actuals_log, val_preds_log))
    
    print("-" * 30)
    print(f"RECURSIVE MODEL VALIDATION RMSLE: {rmsle:.5f}")
    print("-" * 30)

if __name__ == "__main__":
    main()
