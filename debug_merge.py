import pandas as pd
import os

def debug_merge():
    print("Loading data...")
    sample_sub = pd.read_csv('data/sample_submission.csv', sep='|')
    test = pd.read_csv('data/test.csv', sep='|')
    
    print("Converting types...")
    sample_sub['week_start_date'] = pd.to_datetime(sample_sub['week_start_date'])
    
    if 'date' in test.columns:
        test['date'] = pd.to_datetime(test['date'])
        test = test.rename(columns={'date': 'week_start_date'})
    elif 'week_start_date' in test.columns:
        test['week_start_date'] = pd.to_datetime(test['week_start_date'])
        
    sample_sub['channel_type'] = sample_sub['channel_type'].astype(str)
    test['channel_type'] = test['channel_type'].astype(str)
    
    sample_sub['product_id'] = sample_sub['product_id'].astype(int)
    test['product_id'] = test['product_id'].astype(int)
    
    print("Checking keys...")
    keys = ['product_id', 'channel_type', 'week_start_date']
    
    # Check for duplicates in keys
    print(f"Sample sub duplicates: {sample_sub.duplicated(subset=keys).sum()}")
    print(f"Test duplicates: {test.duplicated(subset=keys).sum()}")
    
    # Merge
    merged = sample_sub.merge(test, on=keys, how='left', indicator=True)
    
    print("Merge results:")
    print(merged['_merge'].value_counts())
    
    if (merged['_merge'] == 'left_only').any():
        print("Rows in sample_submission but not in test:")
        print(merged[merged['_merge'] == 'left_only'].head())
        
        # Check why they didn't match
        missing = merged[merged['_merge'] == 'left_only']
        first_missing = missing.iloc[0]
        print("\nFirst missing row keys:")
        print(first_missing[keys])
        
        # Check if this product exists in test at all
        prod = first_missing['product_id']
        print(f"\nTest rows for product {prod}:")
        print(test[test['product_id'] == prod].head())
        
    print(f"Max product_id: {test['product_id'].max()}")

if __name__ == "__main__":
    debug_merge()
