import pandas as pd
import numpy as np

def analyze():
    print("Loading data...")
    train = pd.read_csv('data/train.csv', sep='|', parse_dates=['date'])
    test = pd.read_csv('data/test.csv', sep='|', parse_dates=['date'])
    
    # Add year/month
    train['year'] = train['date'].dt.year
    train['month'] = train['date'].dt.month
    train['week'] = train['date'].dt.isocalendar().week.astype(int)
    
    test_weeks = test['date'].dt.isocalendar().week.unique()
    print(f"Test Weeks: {test_weeks}")
    
    # Check products in test
    test_prods = set(test['product_id'].unique())
    train_prods = set(train['product_id'].unique())
    
    new_prods = test_prods - train_prods
    print(f"New products in test (never seen in train): {len(new_prods)}")
    
    # Check products with history in test weeks (in previous years)
    # Filter train for test weeks
    history_mask = train['week'].isin(test_weeks)
    prods_with_history = set(train[history_mask]['product_id'].unique())
    
    prods_without_history = test_prods - prods_with_history
    print(f"Products in test without history in these specific weeks: {len(prods_without_history)} out of {len(test_prods)}")
    
    # Analyze Trend
    # Compare Jan-Apr 2024 vs Jan-Apr 2025
    mask_2024 = (train['year'] == 2024) & (train['month'].isin([1, 2, 3, 4]))
    mask_2025 = (train['year'] == 2025) & (train['month'].isin([1, 2, 3, 4]))
    
    sales_2024 = train[mask_2024]['sales_quantity_sum'].sum()
    sales_2025 = train[mask_2025]['sales_quantity_sum'].sum()
    
    print(f"Jan-Apr Sales 2024: {sales_2024}")
    print(f"Jan-Apr Sales 2025: {sales_2025}")
    print(f"Growth Ratio: {sales_2025 / sales_2024:.4f}")

if __name__ == "__main__":
    analyze()
