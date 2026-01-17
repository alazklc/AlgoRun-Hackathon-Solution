import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, ExtraTreesRegressor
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
    
    if 'product_agg_level' in product_groups.columns:
        product_groups = product_groups.rename(columns={'product_agg_level': 'product_id'})
        
    return train, test, price, promotion, product_groups, sample_sub

def create_date_features(df):
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['week'] = df['date'].dt.isocalendar().week.astype(int)
    df['quarter'] = df['date'].dt.quarter
    return df

def get_lags(df, lags, col='sales_quantity_sum'):
    # Fast lag generation
    # Assumes df is sorted by product, channel, date
    grp = df.groupby(['product_id', 'channel_type'])[col]
    for lag in lags:
        df[f'lag_{lag}'] = grp.shift(lag)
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
    df = create_date_features(df)
    
    # Sort for time series
    df = df.sort_values(['product_id', 'channel_type', 'date']).reset_index(drop=True)
    
    # === FEATURES ===
    print("Generating features...")
    
    # 1. Price Features
    grp_price = df.groupby(['product_id', 'channel_type'])['price_with_tax']
    df['price_roll_mean_12'] = grp_price.transform(lambda x: x.rolling(12, min_periods=1).mean())
    df['price_relative'] = df['price_with_tax'] / df['price_roll_mean_12']
    df['price_relative'] = df['price_relative'].replace([np.inf, -np.inf], 0).fillna(0)
    df['price_pct_change'] = grp_price.pct_change().fillna(0)
    df['price_pct_change'] = df['price_pct_change'].replace([np.inf, -np.inf], 0)
    
    # 2. Lags (Short lags for recursion)
    lags = [1, 2, 3, 4, 8, 12]
    df['eval_set'] = df['sales_quantity_sum'] # Working column
    df = get_lags(df, lags, col='eval_set')
    
    # 3. Rolling on lags
    df['rolling_mean_recent'] = df[['lag_1', 'lag_2', 'lag_3', 'lag_4']].mean(axis=1)
    df['rolling_std_recent'] = df[['lag_1', 'lag_2', 'lag_3', 'lag_4']].std(axis=1)
    
    # 4. Interactions
    df['prod_channel'] = df['product_id'].astype(str) + '_' + df['channel_type'].astype(str)
    
    # === TRAINING ===
    print("Training Ensemble...")
    
    # Features list
    features = [col for col in df.columns if col.startswith('lag_') or col.startswith('rolling_') or col in 
                ['price_with_tax', 'price_relative', 'price_pct_change', 
                 'year', 'month', 'week', 'quarter', 'store_count_max', 'stock_days',
                 'product_id', 'brand_code', 'product_hierarchy_3', 'product_hierarchy_4', 
                 'prod_channel']]
                 
    print(f"Features ({len(features)}): {features}")
    
    train_mask = (df['is_train'] == 1)
    X_train = df[train_mask][features].copy()
    y_train = np.log1p(df[train_mask]['sales_quantity_sum'])
    
    # Target Encoding
    high_card_cols = ['product_id', 'brand_code', 'product_hierarchy_3', 'product_hierarchy_4', 'prod_channel']
    high_card_cols = [c for c in high_card_cols if c in X_train.columns]
    
    enc = TargetEncoder(smooth="auto", random_state=42)
    X_train[high_card_cols] = enc.fit_transform(X_train[high_card_cols], y_train)
    
    # Define Models
    models = {
        'hgbr': HistGradientBoostingRegressor(
            loss='squared_error', max_iter=300, learning_rate=0.1, max_depth=8, 
            categorical_features='from_dtype', random_state=42, verbose=0
        ),
        'rf': RandomForestRegressor(
            n_estimators=50, max_depth=12, n_jobs=-1, random_state=42, verbose=0
        ),
        'et': ExtraTreesRegressor(
            n_estimators=50, max_depth=12, n_jobs=-1, random_state=42, verbose=0
        )
    }
    
    # Fit Models
    for name, model in models.items():
        print(f"Fitting {name}...")
        model.fit(X_train, y_train)
        
    # === RECURSIVE PREDICTION ===
    print("Starting Recursive Prediction...")
    
    test_dates = sorted(df[df['is_train'] == 0]['date'].unique())
    
    # Pre-encode test categorical features
    # Note: TargetEncoder needs to be applied to test data using the fitted encoder
    # But we need to do it inside the loop or pre-calculate?
    # The categorical features are static, so we can pre-calculate the encoded values for the whole DF
    # But TargetEncoder fits on X, y. We can just transform the relevant columns in df.
    
    # Let's create a copy of df with encoded features for prediction
    df_encoded = df.copy()
    df_encoded[high_card_cols] = enc.transform(df[high_card_cols])
    
    for current_date in test_dates:
        print(f"Predicting for {current_date}...")
        current_mask = (df['date'] == current_date)
        
        # 1. Update Lags (using raw df)
        for lag in lags:
            prev_date = pd.Timestamp(current_date) - pd.Timedelta(weeks=lag)
            prev_vals = df.loc[df['date'] == prev_date, ['product_id', 'channel_type', 'eval_set']]
            lookup = dict(zip(zip(prev_vals['product_id'], prev_vals['channel_type']), prev_vals['eval_set']))
            current_idx = zip(df.loc[current_mask, 'product_id'], df.loc[current_mask, 'channel_type'])
            new_lags = [lookup.get(k, np.nan) for k in current_idx]
            df.loc[current_mask, f'lag_{lag}'] = new_lags
            df_encoded.loc[current_mask, f'lag_{lag}'] = new_lags # Update encoded df too
            
        # 2. Update Rolling
        df.loc[current_mask, 'rolling_mean_recent'] = df.loc[current_mask, ['lag_1', 'lag_2', 'lag_3', 'lag_4']].mean(axis=1)
        df.loc[current_mask, 'rolling_std_recent'] = df.loc[current_mask, ['lag_1', 'lag_2', 'lag_3', 'lag_4']].std(axis=1)
        
        df_encoded.loc[current_mask, 'rolling_mean_recent'] = df.loc[current_mask, 'rolling_mean_recent']
        df_encoded.loc[current_mask, 'rolling_std_recent'] = df.loc[current_mask, 'rolling_std_recent']
        
        # 3. Predict
        X_test = df_encoded.loc[current_mask, features].copy()
        
        # Ensemble Prediction
        preds_log_ensemble = np.zeros(len(X_test))
        for name, model in models.items():
            preds_log_ensemble += model.predict(X_test)
            
        preds_log_ensemble /= len(models)
        preds = np.expm1(preds_log_ensemble)
        preds = np.maximum(preds, 0)
        
        # 4. Update eval_set
        df.loc[current_mask, 'eval_set'] = preds
        df.loc[current_mask, 'prediction'] = preds
        
    # === SUBMISSION ===
    print("Generating submission...")
    sample_sub = pd.read_csv('data/sample_submission.csv', sep='|')
    sample_sub['week_start_date'] = pd.to_datetime(sample_sub['week_start_date'])
    
    preds_df = df[df['is_train'] == 0][['product_id', 'channel_type', 'date', 'prediction']].copy()
    preds_df = preds_df.rename(columns={'date': 'week_start_date'})
    
    preds_df['channel_type'] = preds_df['channel_type'].astype(str)
    sample_sub['channel_type'] = sample_sub['channel_type'].astype(str)
    
    final_sub = sample_sub[['product_id', 'channel_type', 'week_start_date']].merge(
        preds_df,
        on=['product_id', 'channel_type', 'week_start_date'],
        how='left'
    )
    
    final_sub['prediction'] = final_sub['prediction'].fillna(0)
    final_sub.to_csv('submission.csv', sep='|', index=False)
    print("Saved Ensemble Submission to submission.csv")
    
    # Stats
    print(f"Mean Prediction: {final_sub['prediction'].mean():.4f}")
    print(f"Max Prediction: {final_sub['prediction'].max():.4f}")

if __name__ == "__main__":
    main()
