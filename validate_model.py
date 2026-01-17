import pandas as pd
import numpy as np
from sklearn.preprocessing import TargetEncoder
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error

def validate():
    print("Loading feature data...")
    train = pd.read_pickle('train_features.pkl')
    
    target = 'sales_quantity_sum'
    drop_cols = ['sales_quantity_sum', 'sales_revenue_sum', 'date', 'prediction', 'is_train', 'sales_shift_8', 'price_global_avg']
    features = [c for c in train.columns if c not in drop_cols]
    
    print(f"Features ({len(features)}): {features}")
    
    # Sort by date
    train = train.sort_values('date')
    
    # Create interaction features (same as train_model.py)
    print("Creating interaction features...")
    train['prod_channel'] = train['product_id'].astype(str) + '_' + train['channel_type'].astype(str)
    if 'brand_code' in train.columns:
        train['brand_channel'] = train['brand_code'].astype(str) + '_' + train['channel_type'].astype(str)
    
    train['prod_channel'] = train['prod_channel'].astype('category')
    if 'brand_channel' in train.columns:
        train['brand_channel'] = train['brand_channel'].astype('category')
        
    # Add advanced price features if they exist in the pickle (they should if feature_engineering was run)
    # If not, we might need to recreate them, but let's assume they are there or we can't validate easily without reloading everything.
    # Actually, feature_engineering.py saved them to train_features.pkl.
    
    features = [c for c in train.columns if c not in drop_cols]
    print(f"Features ({len(features)}): {features}")
    
    # Validation Split (Last 8 weeks)
    max_date = train['date'].max()
    val_start_date = max_date - pd.Timedelta(weeks=8)
    
    print(f"Validation start: {val_start_date}")
    
    # Split Data
    train_split = train[train['date'] < val_start_date].copy()
    val_split = train[train['date'] >= val_start_date].copy()
    
    # === RE-CALCULATE GLOBAL AVERAGES TO PREVENT LEAKAGE ===
    print("Recalculating global averages on training split (No Leakage)...")
    
    # 1. Product-Channel Average
    prod_chan_avg = train_split.groupby(['product_id', 'channel_type'])['sales_quantity_sum'].mean().reset_index()
    prod_chan_avg.columns = ['product_id', 'channel_type', 'global_avg_sales_prod_chan_new']
    
    # 2. Product Average
    prod_avg = train_split.groupby('product_id')['sales_quantity_sum'].mean().reset_index()
    prod_avg.columns = ['product_id', 'global_avg_sales_prod_new']
    
    # 3. Channel Average
    chan_avg = train_split.groupby('channel_type')['sales_quantity_sum'].mean().reset_index()
    chan_avg.columns = ['channel_type', 'global_avg_sales_chan_new']
    
    # Merge back to splits
    # Drop old leaked columns if they exist
    cols_to_drop = ['global_avg_sales_prod_chan', 'global_avg_sales_prod', 'global_avg_sales_chan']
    train_split = train_split.drop(columns=[c for c in cols_to_drop if c in train_split.columns])
    val_split = val_split.drop(columns=[c for c in cols_to_drop if c in val_split.columns])
    
    # Merge new (using left join)
    train_split = train_split.merge(prod_chan_avg, on=['product_id', 'channel_type'], how='left')
    train_split = train_split.merge(prod_avg, on='product_id', how='left')
    train_split = train_split.merge(chan_avg, on='channel_type', how='left')
    
    val_split = val_split.merge(prod_chan_avg, on=['product_id', 'channel_type'], how='left')
    val_split = val_split.merge(prod_avg, on='product_id', how='left')
    val_split = val_split.merge(chan_avg, on='channel_type', how='left')
    
    # Fill NaNs with global mean of train_split
    global_mean = train_split['sales_quantity_sum'].mean()
    for col in ['global_avg_sales_prod_chan_new', 'global_avg_sales_prod_new', 'global_avg_sales_chan_new']:
        train_split[col] = train_split[col].fillna(global_mean)
        val_split[col] = val_split[col].fillna(global_mean)
        
    # Rename back to original names for model compatibility
    rename_dict = {
        'global_avg_sales_prod_chan_new': 'global_avg_sales_prod_chan',
        'global_avg_sales_prod_new': 'global_avg_sales_prod',
        'global_avg_sales_chan_new': 'global_avg_sales_chan'
    }
    train_split = train_split.rename(columns=rename_dict)
    val_split = val_split.rename(columns=rename_dict)
    
    # Prepare X and y
    X_train = train_split[features].copy()
    y_train = train_split[target]
    
    X_val = val_split[features].copy()
    y_val = val_split[target]
    
    print("Log transforming target...")
    y_train = np.log1p(y_train)
    y_val = np.log1p(y_val)
    
    # Target Encoding
    high_card_cols = ['product_id', 'brand_code', 'product_hierarchy_3', 'product_hierarchy_4', 'prod_channel', 'brand_channel']
    high_card_cols = [c for c in high_card_cols if c in X_train.columns]
    
    print(f"Target encoding: {high_card_cols}")
    enc = TargetEncoder(smooth="auto", random_state=42)
    X_train[high_card_cols] = enc.fit_transform(X_train[high_card_cols], y_train)
    X_val[high_card_cols] = enc.transform(X_val[high_card_cols])
    
    print("Training Ensemble...")
    models_config = [
        {
            'name': 'Default',
            'params': {
                'loss': 'squared_error',
                'max_iter': 500,
                'learning_rate': 0.1,
                'max_depth': 8,
                'early_stopping': True,
                'categorical_features': 'from_dtype',
                'verbose': 0,
                'random_state': 42
            }
        },
        {
            'name': 'Conservative',
            'params': {
                'loss': 'squared_error',
                'max_iter': 700,
                'learning_rate': 0.05,
                'max_depth': 10,
                'l2_regularization': 1.0,
                'early_stopping': True,
                'categorical_features': 'from_dtype',
                'verbose': 0,
                'random_state': 43
            }
        },
        {
            'name': 'Aggressive',
            'params': {
                'loss': 'squared_error',
                'max_iter': 400,
                'learning_rate': 0.15,
                'max_depth': 6,
                'l2_regularization': 0.1,
                'early_stopping': True,
                'categorical_features': 'from_dtype',
                'verbose': 0,
                'random_state': 44
            }
        }
    ]
    
    val_preds_log_all = []
    rmsle_scores = []
    
    for config in models_config:
        print(f"Training {config['name']}...")
        model = HistGradientBoostingRegressor(**config['params'])
        model.fit(X_train, y_train)
        
        val_pred = model.predict(X_val)
        rmsle = np.sqrt(mean_squared_error(y_val, val_pred))
        rmsle_scores.append(rmsle)
        val_preds_log_all.append(val_pred)
        print(f"{config['name']} RMSLE: {rmsle:.5f}")
        
    # Calculate Optimized Weights
    # W = 1 / RMSLE
    weights = [1/s for s in rmsle_scores]
    total_w = sum(weights)
    weights = [w/total_w for w in weights]
    
    print(f"Weights: {weights}")
    
    # Weighted Ensemble Average
    val_preds_ensemble = np.zeros(len(X_val))
    for i, preds in enumerate(val_preds_log_all):
        val_preds_ensemble += preds * weights[i]
        
    ensemble_rmsle = np.sqrt(mean_squared_error(y_val, val_preds_ensemble))
    
    print("-" * 30)
    print(f"FINAL FULL POWER ESTIMATED RMSLE: {ensemble_rmsle:.5f}")
    print("-" * 30)

if __name__ == "__main__":
    validate()
