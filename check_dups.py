import pandas as pd
import os

data_dir = '/Users/alazkilic/Desktop/algorunhackathon/data'

def check_duplicates():
    files = {
        'price': 'price.csv',
        'promotion': 'promotion.csv',
        'product_groups': 'product_groups.csv'
    }
    
    for name, file in files.items():
        print(f"Checking {name}...")
        df = pd.read_csv(os.path.join(data_dir, file), sep='|')
        
        if name == 'product_groups':
            subset = ['product_agg_level']
        elif name == 'price':
            subset = ['product_id', 'channel_type', 'date']
        elif name == 'promotion':
            subset = ['product_id', 'channel_type', 'date']
            
        dups = df.duplicated(subset=subset).sum()
        print(f"Duplicates in {name} (subset={subset}): {dups}")
        if dups > 0:
            print(df[df.duplicated(subset=subset, keep=False)].head())

if __name__ == "__main__":
    check_duplicates()
