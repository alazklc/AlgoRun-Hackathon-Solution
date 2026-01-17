import pandas as pd
df = pd.read_csv('data/train.csv', sep='|', parse_dates=['date'])
print(f"Min Date: {df['date'].min()}")
print(f"Max Date: {df['date'].max()}")
print(f"Total Days: {(df['date'].max() - df['date'].min()).days}")
print(f"Total Years: {(df['date'].max() - df['date'].min()).days / 365.25}")
