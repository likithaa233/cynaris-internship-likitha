import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.model_selection import train_test_split

np.random.seed(42)
n = 100
# Dataset with outliers in income
df = pd.DataFrame({
    'age':    np.random.randint(20, 65, n).astype(float),
    'income': np.random.exponential(scale=40000, size=n),  # skewed, has outliers
    'score':  np.random.uniform(40, 100, n).round(1),
})
# Add a few extreme outliers
df.loc[[0,1,2], 'income'] = [500000, 750000, 1200000]

print('=== Before Scaling ===')
print(df.describe().round(0))

# Split FIRST, then scale
X_train, X_test = train_test_split(df, test_size=0.2, random_state=42)

results = {}
for name, scaler in [('StandardScaler', StandardScaler()),
                      ('MinMaxScaler',   MinMaxScaler()),
                      ('RobustScaler',   RobustScaler())]:
    s = scaler
    Xtr = s.fit_transform(X_train)
    Xte = s.transform(X_test)
    results[name] = {
        'train_mean': Xtr.mean(axis=0).round(3),
        'train_std':  Xtr.std(axis=0).round(3),
        'train_min':  Xtr.min(axis=0).round(3),
        'train_max':  Xtr.max(axis=0).round(3),
    }

for name, stats in results.items():
    print(f'\n=== {name} ===')
    for k, v in stats.items():
        print(f'  {k}: {v}')
