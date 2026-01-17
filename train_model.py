from sklearn.ensemble import HistGradientBoostingRegressor
import numpy as np
import pandas as pd
from sklearn.preprocessing import TargetEncoder
from sklearn.metrics import mean_squared_error

def train_model():
    print("Loading feature data...")
    train = pd.read_pickle('train_features.pkl')
    test = pd.read_pickle('test_features.pkl')
    
    # Target
    target = 'sales_quantity_sum'
    
    # Features
    # Keep stock_days and store_count_max - they might be useful
    drop_cols = ['sales_quantity_sum', 'sales_revenue_sum', 'date', 'prediction', 'is_train', 'sales_shift_8', 'price_global_avg']
    features = [c for c in train.columns if c not in drop_cols]
    
    print(f"Features: {features}")
    
    # Sort by date
    train = train.sort_values('date')
    
    # === CREATE INTERACTION FEATURES ===
    print("Creating interaction features...")
    # Product x Channel interaction
    train['prod_channel'] = train['product_id'].astype(str) + '_' + train['channel_type'].astype(str)
    test['prod_channel'] = test['product_id'].astype(str) + '_' + test['channel_type'].astype(str)
    
    # Brand x Channel interaction
    if 'brand_code' in train.columns:
        train['brand_channel'] = train['brand_code'].astype(str) + '_' + train['channel_type'].astype(str)
        test['brand_channel'] = test['brand_code'].astype(str) + '_' + test['channel_type'].astype(str)
    
    # Convert interactions to category
    train['prod_channel'] = train['prod_channel'].astype('category')
    test['prod_channel'] = test['prod_channel'].astype('category')
    if 'brand_channel' in train.columns:
        train['brand_channel'] = train['brand_channel'].astype('category')
        test['brand_channel'] = test['brand_channel'].astype('category')
    
    # Update features list
    features = [c for c in train.columns if c not in drop_cols]
    print(f"Updated features (with interactions): {len(features)} features")
    
    # === TRAIN ON FULL DATA (NO VALIDATION SPLIT) ===
    # We already validated our hyperparameters. Now use ALL data for final submission.
    print("\n*** TRAINING ON FULL DATASET (NO VALIDATION SPLIT) ***")
    print("Using all available training data (FULL HISTORY) to maximize model performance...")
    
    # Use ALL data (no 1.5 year limit)
    # train_start_date = train['date'].max() - pd.Timedelta(weeks=78)
    # train_subset = train[train['date'] >= train_start_date]
    train_subset = train.copy()
    
    X_train_full = train_subset[features].copy()
    y_train_full = train_subset[target]
    
    X_test = test[features].copy()
    
    # Log transform target for RMSLE
    print("Log transforming target...")
    y_train_full = np.log1p(y_train_full)
    
    print(f"Full training shape: {X_train_full.shape}")
    
    # Target Encoding
    high_card_cols = ['product_id', 'brand_code', 'product_hierarchy_3', 'product_hierarchy_4', 'prod_channel']
    if 'brand_channel' in X_train_full.columns:
        high_card_cols.append('brand_channel')
    high_card_cols = [c for c in high_card_cols if c in X_train_full.columns]
    
    print(f"Target encoding: {high_card_cols}")
    enc = TargetEncoder(smooth="auto", random_state=42)
    
    # Fit on full training data
    X_train_full[high_card_cols] = enc.fit_transform(X_train_full[high_card_cols], y_train_full)
    X_test[high_card_cols] = enc.transform(X_test[high_card_cols])
    
    print("Training Diverse Ensemble on FULL DATA (HistGradientBoostingRegressor)...")
    
    # Define models with different hyperparameters - INCREASED ITERATIONS
    test_preds_log_all = []
    
    # Reverting to "Full Power" Configuration (3 Models)
    # Aggressive model is included as requested.
    
    models_config = [
        {
            'name': 'Default',
            'params': {
                'loss': 'squared_error',
                'max_iter': 500,
                'learning_rate': 0.1,
                'max_depth': 8,
                'early_stopping': False, # Full training
                'categorical_features': 'from_dtype',
                'verbose': 1,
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
                'early_stopping': False, # Full training
                'categorical_features': 'from_dtype',
                'verbose': 1,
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
                'early_stopping': False, # Full training
                'categorical_features': 'from_dtype',
                'verbose': 1,
                'random_state': 44
            }
        }
    ]
    
    for config in models_config:
        print(f"\nTraining {config['name']} model...")
        model = HistGradientBoostingRegressor(**config['params'])
        
        model.fit(X_train_full, y_train_full)
        
        # Predict on test
        test_preds_log_all.append(model.predict(X_test))
        
    # Weighted Average based on "Full Power" Validation RMSLE
    # Default: 0.3296
    # Conservative: 0.3345
    # Aggressive: 0.3359
    
    w_def = 0.3296
    w_con = 0.3345
    w_agg = 0.3359
    
    print(f"\nEnsemble Weights (Full Power):")
    print(f"Default: {w_def:.4f}")
    print(f"Conservative: {w_con:.4f}")
    print(f"Aggressive: {w_agg:.4f}")
    
    print("\nAveraging ensemble predictions (Weighted)...")
    test_preds_log = (
        test_preds_log_all[0] * w_def + 
        test_preds_log_all[1] * w_con + 
        test_preds_log_all[2] * w_agg
    )
    
    # Inverse transform
    preds = np.expm1(test_preds_log)
    
    # Clip negative predictions
    preds = np.maximum(preds, 0)
    
    # Create submission using sample_submission.csv as template
    print("Creating submission...")
    sample_sub = pd.read_csv('data/sample_submission.csv', sep='|')
    sample_sub['week_start_date'] = pd.to_datetime(sample_sub['week_start_date'])
    
    # Create a dataframe with predictions
    preds_df = test[['product_id', 'channel_type', 'date']].copy()
    preds_df['prediction'] = preds
    preds_df = preds_df.rename(columns={'date': 'week_start_date'})
    
    # Ensure types match for merge
    preds_df['channel_type'] = preds_df['channel_type'].astype(str)
    sample_sub['channel_type'] = sample_sub['channel_type'].astype(str)
    
    preds_df['product_id'] = preds_df['product_id'].astype(int)
    sample_sub['product_id'] = sample_sub['product_id'].astype(int)
    
    # Merge predictions into sample_submission
    # This ensures we respect the order and rows of sample_submission
    submission = sample_sub[['product_id', 'channel_type', 'week_start_date']].merge(
        preds_df, 
        on=['product_id', 'channel_type', 'week_start_date'], 
        how='left'
    )
    
    # Fill missing predictions with 0 (should not happen if test covers all)
    if submission['prediction'].isnull().any():
        print("WARNING: Some rows in sample_submission were not predicted. Filling with 0.")
        submission['prediction'] = submission['prediction'].fillna(0)
        
    submission.to_csv('submission.csv', sep='|', index=False)
    print("Saved submission.csv")

if __name__ == "__main__":
    train_model()
