import pandas as pd
import numpy as np
import os

data_dir = '/Users/alazkilic/Desktop/algorunhackathon/data'

def load_data():
    files = {
        'train': 'train.csv',
        'test': 'test.csv',
        'price': 'price.csv',
        'promotion': 'promotion.csv',
        'product_groups': 'product_groups.csv'
    }
    dfs = {}
    for name, file in files.items():
        print(f"Loading {name}...")
        dfs[name] = pd.read_csv(os.path.join(data_dir, file), sep='|')
    return dfs

def preprocess():
    dfs = load_data()
    
    train = dfs['train']
    test = dfs['test']
    price = dfs['price']
    promo = dfs['promotion']
    prod_groups = dfs['product_groups']
    
    # Standardize date columns
    print("Converting dates...")
    train['date'] = pd.to_datetime(train['date'])
    # test['date'] = pd.to_datetime(train['date']) # ERROR: This was overwriting test dates!
    
    # In explore output: test columns: ['product_id', 'channel_type', 'date']
    test['date'] = pd.to_datetime(test['date'])
    
    price['date'] = pd.to_datetime(price['date'])
    promo['date'] = pd.to_datetime(promo['date'])
    
    # Rename product_agg_level to product_id
    prod_groups = prod_groups.rename(columns={'product_agg_level': 'product_id'})
    
    # Merge product info
    print("Merging product info...")
    train = train.merge(prod_groups, on='product_id', how='left')
    test = test.merge(prod_groups, on='product_id', how='left')
    
    # Merge price
    # Price might be daily or weekly. Let's assume we need to merge on date.
    # If price is sparse, we might need to forward fill.
    # For now, let's try direct merge and see missing values.
    print("Merging price...")
    train = train.merge(price, on=['product_id', 'channel_type', 'date'], how='left')
    test = test.merge(price, on=['product_id', 'channel_type', 'date'], how='left')
    
    # Merge promotion
    # Promotion might have multiple entries per date/product/channel?
    # Or it might be a flag.
    # Let's aggregate promotion just in case.
    print("Merging promotion...")
    # Checking promo structure. If it's just 'promo_type', maybe we can pivot or count.
    # For simplicity, let's just merge and see.
    # If there are duplicates, this merge will explode.
    # Let's check for duplicates in promo first.
    if promo.duplicated(subset=['product_id', 'channel_type', 'date']).any():
        print("Warning: Duplicates in promotion data. Aggregating...")
        # Simple aggregation: count of promos or list of types
        # Let's just take the first one for now or create a flag
        promo_agg = promo.groupby(['product_id', 'channel_type', 'date'])['promo_type'].first().reset_index()
        train = train.merge(promo_agg, on=['product_id', 'channel_type', 'date'], how='left')
        test = test.merge(promo_agg, on=['product_id', 'channel_type', 'date'], how='left')
    else:
        train = train.merge(promo, on=['product_id', 'channel_type', 'date'], how='left')
        test = test.merge(promo, on=['product_id', 'channel_type', 'date'], how='left')

    # Fill missing values
    # Price: ffill? or mean?
    # Promo: 0 or 'No Promo'
    
    print("Train shape:", train.shape)
    print("Test shape:", test.shape)
    
    # Save processed data
    train.to_pickle('train_processed.pkl')
    test.to_pickle('test_processed.pkl')
    print("Saved processed data.")

if __name__ == "__main__":
    preprocess()
