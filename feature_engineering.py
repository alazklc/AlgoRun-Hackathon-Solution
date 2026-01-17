import pandas as pd
import numpy as np

def create_features(df):
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    
    # Date features
    df['week'] = df['date'].dt.isocalendar().week.astype(int)
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    df['quarter'] = df['date'].dt.quarter
    # df['dayofyear'] = df['date'].dt.dayofyear # Might be redundant with week
    
    # Encode categorical variables
    # product_id, channel_type, brand_code, hierarchies
    # We can use LabelEncoding or just let LightGBM handle categorical features (if type is category)
    
    # Convert all object columns to category
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].astype('category')
            
    # Also ensure specific columns are category if they are not already (e.g. integers that are actually categorical)
    cat_cols = ['channel_type', 'brand_code', 'product_hierarchy_1', 'product_hierarchy_2', 'product_hierarchy_3', 'product_hierarchy_4', 'promo_type']
    for col in cat_cols:
        if col in df.columns and df[col].dtype.name != 'category':
            df[col] = df[col].astype('category')
            
    # Optimize types
    float_cols = df.select_dtypes(include=['float64']).columns
    for col in float_cols:
        df[col] = df[col].astype('float32')
        
    int_cols = df.select_dtypes(include=['int64']).columns
    for col in int_cols:
        if col in ['week', 'month', 'quarter']:
            df[col] = df[col].astype('int8')
        elif col == 'year':
            df[col] = df[col].astype('int16')
        else:
            df[col] = df[col].astype('int32')
            
    return df

def main():
    print("Loading processed data...")
    train = pd.read_pickle('train_processed.pkl')
    test = pd.read_pickle('test_processed.pkl')
    
    print("Creating features...")
    
    # Combine for lag features
    # We need to sort by product, channel, date
    train['is_train'] = 1
    test['is_train'] = 0
    
    # Add target to test (filled with NaN) so we can concat
    test['sales_quantity_sum'] = np.nan
    
    # Ensure columns match for concatenation
    # We want all columns from train, and matching ones from test
    cols = list(train.columns)
    # Ensure test has all these columns (fill with NaN if missing)
    for c in cols:
        if c not in test.columns:
            test[c] = np.nan
            
    combined = pd.concat([train[cols], test[cols]], axis=0)
    combined = combined.sort_values(['product_id', 'channel_type', 'date'])
    
    print("Generating lag features...")
    # Lags: 8, 9, 10, 11, 12 weeks
    # We need to shift by group
    # Since data is weekly, 1 shift = 1 week
    grp = combined.groupby(['product_id', 'channel_type'])['sales_quantity_sum']
    
    for lag in [8, 9, 10, 11, 12, 16, 20]:
        combined[f'sales_lag_{lag}'] = grp.shift(lag)
        
    print("Generating rolling features...")
    # Rolling stats on lag 8 (since that's the most recent available for test)
    # We shift by 8 first, then roll
    # Window 4, 8, 12
    shifted = grp.shift(8)
    
    # We need to re-group the shifted series to apply rolling properly?
    # Actually, rolling on groupby object is tricky with shift.
    # Easier way: calculate rolling on the whole column (since it's sorted) but we need to respect groups.
    # Best way: use transform
    
    # Rolling mean/std
    # We use the shift(8) as base because for prediction at T, we only know data up to T-8
    
    # To do this efficiently:
    # 1. Create a shifted column 'sales_shift_8'
    combined['sales_shift_8'] = grp.shift(8)
    
    # 2. Group by ID and apply rolling on this shifted column
    grp_shifted = combined.groupby(['product_id', 'channel_type'])['sales_shift_8']
    
    for window in [4, 8, 12]:
        combined[f'sales_roll_mean_{window}'] = grp_shifted.transform(lambda x: x.rolling(window, min_periods=1).mean())
        combined[f'sales_roll_std_{window}'] = grp_shifted.transform(lambda x: x.rolling(window, min_periods=1).std())
        
    # Price features
    # Relative price: price / rolling mean price
    # Price is in 'price_with_tax'
    if 'price_with_tax' in combined.columns:
        print("Generating advanced price features...")
        grp_price = combined.groupby(['product_id', 'channel_type'])['price_with_tax']
        
        # 1. Rolling relative price (Short-term context)
        combined['price_roll_mean_12'] = grp_price.transform(lambda x: x.rolling(12, min_periods=1).mean())
        combined['price_relative'] = combined['price_with_tax'] / combined['price_roll_mean_12']
        
        # 2. Price Change (Immediate shock)
        combined['price_pct_change'] = grp_price.pct_change().fillna(0)
        
        # 3. Global relative price (Long-term context)
        # Calculate global mean price for each product
        global_price_map = combined[combined['is_train'] == 1].groupby('product_id')['price_with_tax'].mean()
        combined['price_global_avg'] = combined['product_id'].map(global_price_map)
        combined['price_ratio_global'] = combined['price_with_tax'] / combined['price_global_avg']
        
    # === INTEGRATING INSIGHTS FROM ALTUG SOLUTION ===
    print("Generating global average features (Altug insights)...")
    # 1. Product-Channel Average
    # Note: We must calculate this on TRAIN only to avoid leakage, then map to test
    
    # Prod-Chan Avg
    # Use direct filtering to avoid index mismatch
    prod_chan_avg = combined[combined['is_train'] == 1].groupby(['product_id', 'channel_type'])['sales_quantity_sum'].mean().reset_index()
    prod_chan_avg.columns = ['product_id', 'channel_type', 'global_avg_sales_prod_chan']
    combined = combined.merge(prod_chan_avg, on=['product_id', 'channel_type'], how='left')
    
    # Product Avg
    prod_avg = combined[combined['is_train'] == 1].groupby('product_id')['sales_quantity_sum'].mean().reset_index()
    prod_avg.columns = ['product_id', 'global_avg_sales_prod']
    combined = combined.merge(prod_avg, on='product_id', how='left')
    
    # Channel Avg
    chan_avg = combined[combined['is_train'] == 1].groupby('channel_type')['sales_quantity_sum'].mean().reset_index()
    chan_avg.columns = ['channel_type', 'global_avg_sales_chan']
    combined = combined.merge(chan_avg, on='channel_type', how='left')
    
    # Fill NaNs with overall mean (for new products in test)
    global_mean = combined[combined['is_train'] == 1]['sales_quantity_sum'].mean()
    combined['global_avg_sales_prod_chan'] = combined['global_avg_sales_prod_chan'].fillna(global_mean)
    combined['global_avg_sales_prod'] = combined['global_avg_sales_prod'].fillna(global_mean)
    combined['global_avg_sales_chan'] = combined['global_avg_sales_chan'].fillna(global_mean)
    
    # Split back
    train_processed = combined[combined['is_train'] == 1].copy()
    test_processed = combined[combined['is_train'] == 0].copy()
    
    # Restore original columns plus new features
    # We lost 'sales_quantity_sum' in test (it was NaN or 0), but we need it for train
    # Actually concat kept it but it was NaN in test.
    
    # Add back target to train from original if needed, but it should be there.
    # Let's verify target is correct in train
    
    # Process features for both
    train_processed = create_features(train_processed)
    test_processed = create_features(test_processed)
    
    # Save
    train_processed.to_pickle('train_features.pkl')
    test_processed.to_pickle('test_features.pkl')
    print("Saved feature data.")

if __name__ == "__main__":
    main()
