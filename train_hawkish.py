import pandas as pd
import numpy as np

def load_data():
    print("Loading data...")
    train = pd.read_csv('data/train.csv', sep='|', parse_dates=['date'])
    test = pd.read_csv('data/test.csv', sep='|', parse_dates=['date'])
    product_groups = pd.read_csv('data/product_groups.csv', sep='|')
    
    if 'product_agg_level' in product_groups.columns:
        product_groups = product_groups.rename(columns={'product_agg_level': 'product_id'})
        
    return train, test, product_groups

def main():
    train, test, product_groups = load_data()
    
    # Add date features
    train['year'] = train['date'].dt.year
    train['month'] = train['date'].dt.month
    train['week'] = train['date'].dt.isocalendar().week.astype(int)
    
    # Identify Test Weeks
    test_weeks = test['date'].dt.isocalendar().week.unique()
    print(f"Test Weeks: {test_weeks}")
    
    # Merge product hierarchy for grouping
    train = train.merge(product_groups, on='product_id', how='left')
    
    # 1. Calculate Growth Factors
    # Compare Jan-Apr (Weeks 1-17 approx) 2024 vs 2025
    print("Calculating Growth Factors...")
    
    # Define period for growth calculation
    growth_months = [1, 2, 3, 4]
    
    train_2024 = train[(train['year'] == 2024) & (train['month'].isin(growth_months))]
    train_2025 = train[(train['year'] == 2025) & (train['month'].isin(growth_months))]
    
    # Global Growth
    global_sales_2024 = train_2024['sales_quantity_sum'].sum()
    global_sales_2025 = train_2025['sales_quantity_sum'].sum()
    global_growth = global_sales_2025 / global_sales_2024 if global_sales_2024 > 0 else 1.0
    print(f"Global Growth Factor: {global_growth:.4f}")
    
    # Hierarchy Level Growth (e.g., product_hierarchy_2)
    # We can be more specific if data allows
    grp_2024 = train_2024.groupby('product_hierarchy_2')['sales_quantity_sum'].sum()
    grp_2025 = train_2025.groupby('product_hierarchy_2')['sales_quantity_sum'].sum()
    
    growth_factors = (grp_2025 / grp_2024).fillna(global_growth)
    # Clip extreme growth to avoid exploding predictions
    growth_factors = growth_factors.clip(0.5, 2.0)
    
    print("Hierarchy Growth Factors (Sample):")
    print(growth_factors.head())
    
    # 2. Identify New Products
    # First sale date
    first_sale = train[train['sales_quantity_sum'] > 0].groupby('product_id')['date'].min()
    new_product_cutoff = pd.Timestamp('2024-07-01')
    new_products = first_sale[first_sale > new_product_cutoff].index
    print(f"Identified {len(new_products)} new products.")
    
    # 3. Generate Predictions
    print("Generating Predictions...")
    
    # Prepare submission dataframe
    submission = test[['product_id', 'channel_type', 'date']].copy()
    submission = submission.merge(product_groups, on='product_id', how='left')
    
    # === STRATEGY 1: OLD PRODUCTS (Seasonal Avg * Growth) ===
    # Filter for old products
    old_mask = ~submission['product_id'].isin(new_products)
    
    # Calculate Seasonal Baseline
    # Use same weeks from 2023 and 2024
    seasonal_data = train[
        (train['week'].isin(test_weeks)) & 
        (train['year'].isin([2023, 2024]))
    ]
    
    # Average by Product/Channel/Week
    # Note: We average by week to capture intra-period seasonality if possible, 
    # but since test dates are specific, let's just average by Product/Channel for the whole period 
    # and assume flat distribution? No, better to be week-specific if we can.
    # But test.csv has specific dates.
    
    # Let's calculate average sales for each (product, channel) over the seasonal period
    # And apply it to all test weeks? Or match by week?
    # Matching by week is better.
    
    seasonal_avg = seasonal_data.groupby(['product_id', 'channel_type', 'week'])['sales_quantity_sum'].mean().reset_index()
    
    # Merge into submission
    submission['week'] = submission['date'].dt.isocalendar().week.astype(int)
    
    submission = submission.merge(
        seasonal_avg, 
        on=['product_id', 'channel_type', 'week'], 
        how='left'
    )
    
    # Apply Growth Factor
    submission['growth_factor'] = submission['product_hierarchy_2'].map(growth_factors).fillna(global_growth)
    
    # Prediction for Old Products
    submission.loc[old_mask, 'prediction'] = submission.loc[old_mask, 'sales_quantity_sum'] * submission.loc[old_mask, 'growth_factor']
    
    # Fill NaNs for Old Products (means no history in those weeks) -> 0
    submission.loc[old_mask & submission['prediction'].isna(), 'prediction'] = 0
    
    # === STRATEGY 2: NEW PRODUCTS (Recent Avg) ===
    # Use last 4 weeks (April 2025)
    recent_weeks = [14, 15, 16, 17] # Approx April
    recent_data = train[
        (train['year'] == 2025) & 
        (train['week'].isin(recent_weeks))
    ]
    
    recent_avg = recent_data.groupby(['product_id', 'channel_type'])['sales_quantity_sum'].mean().reset_index()
    recent_avg.rename(columns={'sales_quantity_sum': 'recent_avg'}, inplace=True)
    
    submission = submission.merge(recent_avg, on=['product_id', 'channel_type'], how='left')
    
    # Prediction for New Products
    new_mask = submission['product_id'].isin(new_products)
    submission.loc[new_mask, 'prediction'] = submission.loc[new_mask, 'recent_avg']
    
    # Fill NaNs for New Products -> 0
    submission.loc[new_mask & submission['prediction'].isna(), 'prediction'] = 0
    
    # === FINAL CLEANUP ===
    final_sub = submission[['product_id', 'channel_type', 'date', 'prediction']].copy()
    final_sub['prediction'] = final_sub['prediction'].fillna(0)
    final_sub['prediction'] = np.maximum(final_sub['prediction'], 0) # No negatives
    
    # Format for submission
    final_sub = final_sub.rename(columns={'date': 'week_start_date'})
    
    # Load sample to ensure correct order/rows
    sample_sub = pd.read_csv('data/sample_submission.csv', sep='|')
    sample_sub['week_start_date'] = pd.to_datetime(sample_sub['week_start_date'])
    
    # Ensure types match
    final_sub['channel_type'] = final_sub['channel_type'].astype(str)
    sample_sub['channel_type'] = sample_sub['channel_type'].astype(str)
    
    # Merge
    out = sample_sub[['product_id', 'channel_type', 'week_start_date']].merge(
        final_sub,
        on=['product_id', 'channel_type', 'week_start_date'],
        how='left'
    )
    
    out['prediction'] = out['prediction'].fillna(0)
    
    print("Saving submission...")
    out.to_csv('submission.csv', sep='|', index=False)
    print("Done.")
    
    # Stats
    print(f"Mean Prediction: {out['prediction'].mean():.4f}")
    print(f"Max Prediction: {out['prediction'].max():.4f}")
    print(f"Zero Predictions: {(out['prediction'] == 0).sum()} / {len(out)}")

if __name__ == "__main__":
    main()
