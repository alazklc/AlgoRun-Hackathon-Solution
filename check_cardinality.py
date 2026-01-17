import pandas as pd

def check_cardinality():
    print("Loading feature data...")
    train = pd.read_pickle('train_features.pkl')
    
    cat_cols = ['channel_type', 'brand_code', 'product_hierarchy_1', 'product_hierarchy_2', 'product_hierarchy_3', 'product_hierarchy_4', 'promo_type', 'product_id']
    
    for col in cat_cols:
        if col in train.columns:
            print(f"{col}: {train[col].nunique()} unique values")

if __name__ == "__main__":
    check_cardinality()
