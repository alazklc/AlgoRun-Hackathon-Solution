import pandas as pd
import os

data_dir = '/Users/alazkilic/Desktop/algorunhackathon/data'

files = {
    'train': 'train.csv',
    'test': 'test.csv',
    'price': 'price.csv',
    'promotion': 'promotion.csv',
    'product_groups': 'product_groups.csv',
    'sample_submission': 'sample_submission.csv'
}

dfs = {}

print("Loading data...")
for name, file in files.items():
    path = os.path.join(data_dir, file)
    try:
        df = pd.read_csv(path, sep='|')
        dfs[name] = df
        print(f"\n--- {name} ---")
        print(f"Shape: {df.shape}")
        print("Columns:", df.columns.tolist())
        print("Head:")
        print(df.head())
        print("Missing values:")
        print(df.isnull().sum())
        
        if 'date' in df.columns:
            print(f"Date range: {df['date'].min()} to {df['date'].max()}")
            
    except Exception as e:
        print(f"Error loading {name}: {e}")

print("\nData loading complete.")
