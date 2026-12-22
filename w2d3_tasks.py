import pandas as pd
import numpy as np

np.random.seed(42)
# E-commerce orders dataset
n = 200
df = pd.DataFrame({
    'customer_age':  np.random.randint(18, 70, n),
    'order_value':   np.random.exponential(scale=150, size=n).round(2),
    'items_ordered': np.random.randint(1, 15, n),
    'city_tier':     np.random.choice(['Metro','Tier1','Tier2','Tier3'], n),
    'order_time':    pd.date_range('2024-01-01', periods=n, freq='3h'),
    'returned':      np.random.choice([0, 1], n, p=[0.85, 0.15]),
})

# FEATURE 1: Encode city tier (ordinal)
tier_map = {'Metro': 0, 'Tier1': 1, 'Tier2': 2, 'Tier3': 3}
df['city_code'] = df['city_tier'].map(tier_map)

# FEATURE 2: Date-time extraction
df['hour']        = df['order_time'].dt.hour
df['day_of_week'] = df['order_time'].dt.dayofweek
df['is_weekend']  = (df['day_of_week'] >= 5).astype(int)
df['is_night']    = ((df['hour'] < 6) | (df['hour'] >= 22)).astype(int)

# FEATURE 3: Interaction features
df['value_per_item']  = (df['order_value'] / df['items_ordered']).round(2)
df['high_value_order'] = (df['order_value'] > df['order_value'].quantile(0.75)).astype(int)

# FEATURE 4: Bin age into groups
df['age_group'] = pd.cut(df['customer_age'],
    bins=[0, 25, 35, 50, 100],
    labels=['Young', 'Prime', 'Senior', 'Elder'])

print('=== Engineered Features ===')
print(df[['customer_age','age_group','order_value','high_value_order',
          'is_weekend','value_per_item','returned']].head(10))
print(f'\nReturn rate by weekend: {df.groupby("is_weekend")["returned"].mean().round(3)}')
print(f'Return rate by age group: {df.groupby("age_group")["returned"].mean().round(3)}')
