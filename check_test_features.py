import pandas as pd

def check_test_features():
    print("Loading feature data...")
    test = pd.read_pickle('test_features.pkl')
    
    print("Checking test data consistency...")
    sample_sub = pd.read_csv('data/sample_submission.csv', sep='|')
    sample_sub['week_start_date'] = pd.to_datetime(sample_sub['week_start_date'])
    
    test_check = test[['product_id', 'channel_type', 'date']].copy()
    test_check = test_check.rename(columns={'date': 'week_start_date'})
    test_check['channel_type'] = test_check['channel_type'].astype(str)
    test_check['product_id'] = test_check['product_id'].astype(int)
    sample_sub['channel_type'] = sample_sub['channel_type'].astype(str)
    sample_sub['product_id'] = sample_sub['product_id'].astype(int)
    
    print(f"Test check shape: {test_check.shape}")
    print(f"Sample sub shape: {sample_sub.shape}")
    
    # Check duplicates in test_check
    dups = test_check.duplicated(subset=['product_id', 'channel_type', 'week_start_date']).sum()
    print(f"Test check duplicates: {dups}")
    
    merged = sample_sub.merge(test_check, on=['product_id', 'channel_type', 'week_start_date'], how='left', indicator=True)
    print(f"Merge results:\n{merged['_merge'].value_counts()}")
    
    print("Sample sub head:")
    print(sample_sub.head())
    print("Test check head:")
    print(test_check.head())
    
    print("Sample sub dtypes:")
    print(sample_sub.dtypes)
    print("Test check dtypes:")
    print(test_check.dtypes)
    
    print("Unique channel_types in sample_sub:", sample_sub['channel_type'].unique())
    print("Unique channel_types in test_check:", test_check['channel_type'].unique())
    
    print("Unique dates in sample_sub:", sample_sub['week_start_date'].unique()[:5])
    print("Unique dates in test_check:", test_check['week_start_date'].unique()[:5])
    
    # Check one product
    prod = sample_sub['product_id'].iloc[0]
    print(f"Checking product {prod}")
    print("Sample sub rows:")
    print(sample_sub[sample_sub['product_id'] == prod])
    print("Test check rows:")
    print(test_check[test_check['product_id'] == prod])

if __name__ == "__main__":
    check_test_features()
