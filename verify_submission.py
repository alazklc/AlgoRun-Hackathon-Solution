import pandas as pd
import os

def verify_submission():
    print("Verifying submission.csv...")
    sub = pd.read_csv('submission.csv', sep='|')
    sample = pd.read_csv('data/sample_submission.csv', sep='|')
    
    print(f"Submission shape: {sub.shape}")
    print(f"Sample shape: {sample.shape}")
    
    if sub.shape != sample.shape:
        print("ERROR: Shape mismatch!")
    
    print("Columns:", sub.columns.tolist())
    expected_cols = ['product_id', 'channel_type', 'week_start_date', 'prediction']
    if sub.columns.tolist() != expected_cols:
        print(f"ERROR: Column mismatch! Expected {expected_cols}")
        
    print("Missing values:")
    print(sub.isnull().sum())
    
    if sub.isnull().any().any():
        print("ERROR: Missing values found!")
        
    print("Negative predictions:")
    print((sub['prediction'] < 0).sum())
    
    print("Head:")
    print(sub.head())
    
    print("Verification complete.")

if __name__ == "__main__":
    verify_submission()
