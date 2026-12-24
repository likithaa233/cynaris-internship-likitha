import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer

np.random.seed(42)
n = 100
# Create dataset with intentional missing values
df = pd.DataFrame({
    'age':      np.random.randint(18, 60, n).astype(float),
    'income':   np.random.normal(50000, 15000, n).round(0),
    'score':    np.random.uniform(0, 100, n).round(1),
    'category': np.random.choice(['A', 'B', 'C'], n),
})

# Introduce missing values
df.loc[np.random.choice(n, 15), 'age'] = np.nan     # 15% missing
df.loc[np.random.choice(n, 30), 'income'] = np.nan  # 30% missing
df.loc[np.random.choice(n, 5),  'category'] = np.nan # 5% missing

print('=== Missing Value Report ===')
missing = df.isnull().sum()
pct = (df.isnull().mean() * 100).round(1)
print(pd.DataFrame({'count': missing, 'pct': pct}))

# Strategy 1: Add missing indicators (do this FIRST)
for col in ['age', 'income']:
    df[f'{col}_missing'] = df[col].isnull().astype(int)

# Strategy 2: Median impute numeric
df['age']    = df['age'].fillna(df['age'].median())
df['category'] = df['category'].fillna(df['category'].mode()[0])

# Strategy 3: KNN impute for correlated numeric feature
knn = KNNImputer(n_neighbors=5)
df['income'] = knn.fit_transform(df[['income']])[:, 0]

print('\n=== After Imputation ===')
print(f'Remaining nulls: {df.isnull().sum().sum()}')
print(df[['age', 'age_missing', 'income', 'income_missing']].describe().round(1))
