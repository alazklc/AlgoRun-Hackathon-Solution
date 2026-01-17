import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import TargetEncoder
import warnings
import gc

warnings.filterwarnings('ignore')

def load_data():
    print("Loading data...")
    train = pd.read_csv('data/train.csv', sep='|', parse_dates=['date'])
    test = pd.read_csv('data/test.csv', sep='|', parse_dates=['date'])
    price = pd.read_csv('data/price.csv', sep='|', parse_dates=['date'])
    promotion = pd.read_csv('data/promotion.csv', sep='|', parse_dates=['date'])
    product_groups = pd.read_csv('data/product_groups.csv', sep='|')
    sample_sub = pd.read_csv('data/sample_submission.csv', sep='|')
    
    # Rename product_agg_level
    if 'product_agg_level' in product_groups.columns:
        product_groups = product_groups.rename(columns={'product_agg_level': 'product_id'})
        
    return train, test, price, promotion, product_groups, sample_sub

def create_features(df):
    print("Creating date features...")
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['week'] = df['date'].dt.isocalendar().week.astype(int)
    df['quarter'] = df['date'].dt.quarter
    return df

def get_lags(df, lags, col='sales_quantity_sum'):
    # Fast lag generation using shift
    # Assumes df is sorted
    for lag in lags:
        df[f'lag_{lag}'] = df.groupby(['product_id', 'channel_type'])[col].shift(lag)
    return df

def main():
    train, test, price, promotion, product_groups, sample_sub = load_data()
    
    print("Preprocessing...")
    train['is_train'] = 1
    test['is_train'] = 0
    test['sales_quantity_sum'] = np.nan
    
    # Combine
    df = pd.concat([train, test], sort=False)
    
    # Merge external data
    df = df.merge(product_groups, on='product_id', how='left')
    df = df.merge(price, on=['product_id', 'channel_type', 'date'], how='left')
    df = df.merge(promotion, on=['product_id', 'channel_type', 'date'], how='left')
    
    # Fill NaNs
    df['price_with_tax'] = df.groupby(['product_id', 'channel_type'])['price_with_tax'].ffill().bfill()
    if df['promo_type'].dtype == 'object':
        df['promo_type'] = df['promo_type'].fillna('No Promo')
    else:
        df['promo_type'] = df['promo_type'].fillna(0)
        
    # Date features
    df = create_features(df)
    
    # Sort for time series
    df = df.sort_values(['product_id', 'channel_type', 'date']).reset_index(drop=True)
    
    # === ADVANCED FEATURES (From my previous best model) ===
    print("Generating advanced features...")
    
    # 1. Price Features
    grp_price = df.groupby(['product_id', 'channel_type'])['price_with_tax']
    df['price_roll_mean_12'] = grp_price.transform(lambda x: x.rolling(12, min_periods=1).mean())
    df['price_relative'] = df['price_with_tax'] / df['price_roll_mean_12']
    df['price_pct_change'] = grp_price.pct_change().fillna(0)
    
    # Global Price Ratio
    global_price_map = df[df['is_train'] == 1].groupby('product_id')['price_with_tax'].mean()
    df['price_global_avg'] = df['product_id'].map(global_price_map)
    df['price_ratio_global'] = df['price_with_tax'] / df['price_global_avg']
    
    # 2. Focused Seasonal Averages (Replacing Global Averages)
    # Calculate on TRAIN only, but focused on the weeks present in the test set
    train_mask = df['is_train'] == 1
    
    # Identify weeks in test set
    test_weeks = df[df['is_train'] == 0]['week'].unique()
    print(f"Focused Average: Using weeks {test_weeks} from history.")
    
    # Filter train data to only these weeks (from any year)
    focused_train_mask = train_mask & (df['week'].isin(test_weeks))
    
    # Calculate averages on this focused subset
    prod_chan_avg = df[focused_train_mask].groupby(['product_id', 'channel_type'])['sales_quantity_sum'].mean().reset_index()
    prod_chan_avg.columns = ['product_id', 'channel_type', 'focused_avg_sales_prod_chan']
    df = df.merge(prod_chan_avg, on=['product_id', 'channel_type'], how='left')
    
    prod_avg = df[focused_train_mask].groupby('product_id')['sales_quantity_sum'].mean().reset_index()
    prod_avg.columns = ['product_id', 'focused_avg_sales_prod']
    df = df.merge(prod_avg, on='product_id', how='left')
    
    chan_avg = df[focused_train_mask].groupby('channel_type')['sales_quantity_sum'].mean().reset_index()
    chan_avg.columns = ['channel_type', 'focused_avg_sales_chan']
    df = df.merge(chan_avg, on='channel_type', how='left')
    
    # Fill focused avg NaNs with the overall mean of the focused subset
    # If a product/channel has no history in these specific weeks, fall back to global mean of these weeks
    focused_global_mean = df[focused_train_mask]['sales_quantity_sum'].mean()
    
    df['focused_avg_sales_prod_chan'] = df['focused_avg_sales_prod_chan'].fillna(focused_global_mean)
    df['focused_avg_sales_prod'] = df['focused_avg_sales_prod'].fillna(focused_global_mean)
    df['focused_avg_sales_chan'] = df['focused_avg_sales_chan'].fillna(focused_global_mean)
    
    # 3. Interactions
    df['prod_channel'] = df['product_id'].astype(str) + '_' + df['channel_type'].astype(str)
    if 'brand_code' in df.columns:
        df['brand_channel'] = df['brand_code'].astype(str) + '_' + df['channel_type'].astype(str)
        
    # === RECURSIVE FEATURES ===
    # We will use SHORT lags because we will predict recursively
    print("Generating initial lags...")
    lags = [1, 2, 3, 4, 8, 12] # Include short lags!
    df['eval_set'] = df['sales_quantity_sum'] # Working column
    df = get_lags(df, lags, col='eval_set')
    
    # Rolling stats on lags (Omer's trick: mean of lags)
    # This avoids O(N) rolling re-computation
    df['rolling_mean_recent'] = df[['lag_1', 'lag_2', 'lag_3', 'lag_4']].mean(axis=1)
    df['rolling_std_recent'] = df[['lag_1', 'lag_2', 'lag_3', 'lag_4']].std(axis=1)
    
    # === TRAINING ===
    print("Training Recursive Model...")
    
    # Use Full History
    train_mask = (df['is_train'] == 1)
    
    features = [col for col in df.columns if col.startswith('lag_') or col.startswith('rolling_') or col in 
                ['price_with_tax', 'price_relative', 'price_pct_change', 'price_ratio_global',
                 'focused_avg_sales_prod_chan', 'focused_avg_sales_prod', 'focused_avg_sales_chan',
                 'year', 'month', 'week', 'quarter', 'store_count_max', 'stock_days',
                 'product_id', 'brand_code', 'product_hierarchy_3', 'product_hierarchy_4', 
                 'prod_channel', 'brand_channel']]
                 
    print(f"Features ({len(features)}): {features}")
    
    X_train = df[train_mask][features].copy()
    y_train = np.log1p(df[train_mask]['sales_quantity_sum'])
    
    # Target Encoding
    high_card_cols = ['product_id', 'brand_code', 'product_hierarchy_3', 'product_hierarchy_4', 'prod_channel', 'brand_channel']
    high_card_cols = [c for c in high_card_cols if c in X_train.columns]
    
    enc = TargetEncoder(smooth="auto", random_state=42)
    X_train[high_card_cols] = enc.fit_transform(X_train[high_card_cols], y_train)
    
    # Train Model (Using HistGradientBoostingRegressor)
    # We'll use a single strong model for recursion speed, or maybe a small ensemble if fast enough.
    # Let's use the "Aggressive" config as it was best performing, but slightly toned down.
    model = HistGradientBoostingRegressor(
        loss='squared_error',
        max_iter=500,
        learning_rate=0.1,
        max_depth=8,
        categorical_features='from_dtype',
        random_state=42,
        verbose=1
    )
    
    model.fit(X_train, y_train)
    
    # === RECURSIVE PREDICTION ===
    print("Starting Recursive Prediction...")
    
    # Get test dates sorted
    test_dates = sorted(df[df['is_train'] == 0]['date'].unique())
    
    # Pre-encode test set categorical features using the fitted encoder
    # We need to do this carefully. The recursive loop updates numerical features (lags), 
    # but categorical features are static. So we can encode them once.
    
    # Actually, we need to update the main DF with encoded values?
    # Or just transform X_test inside the loop.
    # Transforming inside loop is safer but slower.
    # Let's transform the whole DF's categorical columns first?
    # No, TargetEncoder needs target.
    # We can transform the static categorical columns in df for the test set NOW.
    
    # Create a mapping for encoded columns
    # This is tricky because TargetEncoder returns an array.
    # Let's just transform X_test inside the loop. It's only 8 steps.
    
    for current_date in test_dates:
        print(f"Predicting for {current_date}...")
        current_mask = (df['date'] == current_date)
        
        # 1. Update Lags
        # We need to fill lag_N for the current rows based on previous data (which might be predictions)
        # We can use a fast lookup
        
        # Create a lookup from the whole dataframe (including recent predictions)
        # Optimization: We only need data from (current_date - max_lag) to current_date
        # But simple lookup is fine.
        
        for lag in lags:
            prev_date = pd.Timestamp(current_date) - pd.Timedelta(weeks=lag)
            
            # Get values
            # We use a merge/map approach
            prev_vals = df.loc[df['date'] == prev_date, ['product_id', 'channel_type', 'eval_set']]
            
            # Create dict for fast mapping
            # Key: (prod, chan), Value: sales
            # This is much faster than merge inside a loop
            lookup = dict(zip(zip(prev_vals['product_id'], prev_vals['channel_type']), prev_vals['eval_set']))
            
            # Apply to current rows
            # We can use map on a tuple index
            # Construct tuple index for current rows
            current_idx = zip(df.loc[current_mask, 'product_id'], df.loc[current_mask, 'channel_type'])
            
            # Map
            new_lags = [lookup.get(k, np.nan) for k in current_idx]
            df.loc[current_mask, f'lag_{lag}'] = new_lags
            
        # 2. Update Rolling
        df.loc[current_mask, 'rolling_mean_recent'] = df.loc[current_mask, ['lag_1', 'lag_2', 'lag_3', 'lag_4']].mean(axis=1)
        df.loc[current_mask, 'rolling_std_recent'] = df.loc[current_mask, ['lag_1', 'lag_2', 'lag_3', 'lag_4']].std(axis=1)
        
        # 3. Predict
        X_test = df.loc[current_mask, features].copy()
        
        # Apply Target Encoding to test batch
        X_test[high_card_cols] = enc.transform(X_test[high_card_cols])
        
        preds_log = model.predict(X_test)
        preds = np.expm1(preds_log)
        preds = np.maximum(preds, 0)
        
        # 4. Update eval_set for next recursion
        df.loc[current_mask, 'eval_set'] = preds
        df.loc[current_mask, 'prediction'] = preds
        
    # === SUBMISSION ===
    print("Generating submission...")
    sample_sub = pd.read_csv('data/sample_submission.csv', sep='|')
    sample_sub['week_start_date'] = pd.to_datetime(sample_sub['week_start_date'])
    
    preds_df = df[df['is_train'] == 0][['product_id', 'channel_type', 'date', 'prediction']].copy()
    preds_df = preds_df.rename(columns={'date': 'week_start_date'})
    
    # Ensure types match
    preds_df['channel_type'] = preds_df['channel_type'].astype(str)
    sample_sub['channel_type'] = sample_sub['channel_type'].astype(str)
    
    final_sub = sample_sub[['product_id', 'channel_type', 'week_start_date']].merge(
        preds_df,
        on=['product_id', 'channel_type', 'week_start_date'],
        how='left'
    )
    
    final_sub['prediction'] = final_sub['prediction'].fillna(0)
    final_sub.to_csv('submission.csv', sep='|', index=False)
    print("Saved Recursive Submission to submission.csv")

if __name__ == "__main__":
    main()
