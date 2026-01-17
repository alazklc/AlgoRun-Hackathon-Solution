import pandas as pd
import os

data_dir = '/Users/alazkilic/Desktop/algorunhackathon/data'

def check_train_dups():
    print("Checking train...")
    df = pd.read_csv(os.path.join(data_dir, 'train.csv'), sep='|')
    print(f"Original shape: {df.shape}")
    
    subset = ['product_id', 'channel_type', 'date']
    dups = df.duplicated(subset=subset).sum()
    print(f"Duplicates in train (subset={subset}): {dups}")
    if dups > 0:
        print(df[df.duplicated(subset=subset, keep=False)].head())

if __name__ == "__main__":
    check_train_dups()
