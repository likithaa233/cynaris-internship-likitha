import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

np.random.seed(42)

# Build a synthetic HR dataset (similar complexity to Titanic)
n = 500
df = pd.DataFrame({
    'age':        np.random.randint(22, 60, n).astype(float),
    'experience': np.random.randint(0, 30, n).astype(float),
    'salary':     np.random.normal(60000, 20000, n).round(0),
    'department': np.random.choice(['Engineering','Sales','HR','Marketing'], n),
    'education':  np.random.choice(['Bachelor','Master','PhD','Diploma'], n),
    'attrition':  np.random.choice([0, 1], n, p=[0.8, 0.2]),
})
# Introduce missing values
df.loc[np.random.choice(n, 40), 'age'] = np.nan
df.loc[np.random.choice(n, 25), 'salary'] = np.nan

# Feature engineering
df['senior'] = (df['experience'] >= 10).astype(int)

X = df.drop('attrition', axis=1)
y = df['attrition']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Build pipeline
num_cols = ['age', 'experience', 'salary']
cat_cols = ['department', 'education', 'senior']

preprocessor = ColumnTransformer([
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')),
                      ('sc',  StandardScaler())]), num_cols),
    ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                      ('enc', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cat_cols),
])

X_train_p = preprocessor.fit_transform(X_train)
X_test_p  = preprocessor.transform(X_test)

print(f'Input features:  {X_train.shape[1]}')
print(f'Output features: {X_train_p.shape[1]}')
print(f'Train samples:   {X_train_p.shape[0]}')
print(f'Test samples:    {X_test_p.shape[0]}')
print(f'Attrition rate:  {y.mean():.1%}')
print('\n✅ Pipeline complete — zero nulls, scaled, encoded, no leakage!')
print(f'Remaining nulls: {pd.DataFrame(X_train_p).isnull().sum().sum()}')
