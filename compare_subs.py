import pandas as pd
import numpy as np

def compare_submissions():
    print("Loading submissions...")
    my_sub = pd.read_csv('submission.csv', sep='|')
    alt_sub = pd.read_csv('anothersolution/final_submission.csv', sep='|')
    
    print(f"My sub shape: {my_sub.shape}")
    print(f"Alt sub shape: {alt_sub.shape}")
    
    # Check columns
    print(f"My columns: {list(my_sub.columns)}")
    print(f"Alt columns: {list(alt_sub.columns)}")
    
    # Rename alt columns if needed to match
    if 'week_start_date' not in alt_sub.columns and 'date' in alt_sub.columns:
        alt_sub.rename(columns={'date': 'week_start_date'}, inplace=True)
        
    # Merge to compare predictions
    merged = my_sub.merge(alt_sub, on=['product_id', 'channel_type', 'week_start_date'], suffixes=('_my', '_alt'))
    
    print(f"Merged shape: {merged.shape}")
    
    # Calculate correlation
    corr = merged['prediction_my'].corr(merged['prediction_alt'])
    print(f"Prediction Correlation: {corr:.4f}")
    
    # Stats
    print("\nMy Prediction Stats:")
    print(merged['prediction_my'].describe())
    
    print("\nAlt Prediction Stats:")
    print(merged['prediction_alt'].describe())
    
    # Check for zeros
    print(f"\nMy zeros: {(merged['prediction_my'] == 0).sum()}")
    print(f"Alt zeros: {(merged['prediction_alt'] == 0).sum()}")
    
    # Check for negative
    print(f"My negatives: {(merged['prediction_my'] < 0).sum()}")
    print(f"Alt negatives: {(merged['prediction_alt'] < 0).sum()}")

if __name__ == "__main__":
    compare_submissions()
