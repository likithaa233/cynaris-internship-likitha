import pandas as pd
import numpy as np

# Create a sample student dataset
np.random.seed(42)
df = pd.DataFrame({
    'student_id': range(1, 21),
    'name':       [f'Student_{i}' for i in range(1, 21)],
    'age':        np.random.randint(20, 26, 20),
    'math':       np.random.randint(50, 100, 20),
    'python':     np.random.randint(45, 100, 20),
    'ml_score':   np.random.randint(40, 100, 20),
    'attended':   np.random.choice([True, False], 20, p=[0.8, 0.2])
})
# Introduce some missing values
df.loc[[3, 7, 14], 'ml_score'] = np.nan

print('=== Dataset Overview ===')
print(df.head())
print(f'\nShape: {df.shape}')
print(f'Missing values:\n{df.isnull().sum()}')

# Feature engineering
df['ml_score'] = df['ml_score'].fillna(df['ml_score'].median())
df['avg_score'] = df[['math', 'python', 'ml_score']].mean(axis=1).round(1)
df['grade'] = pd.cut(df['avg_score'], bins=[0, 59, 74, 89, 100],
                     labels=['F', 'C', 'B', 'A'])

print('\n=== Grade Distribution ===')
print(df['grade'].value_counts().sort_index())

print('\n=== Top 5 Students ===')
print(df.nlargest(5, 'avg_score')[['name', 'avg_score', 'grade']])

print('\n=== Attendees vs Non-Attendees ===')
print(df.groupby('attended')['avg_score'].agg(['mean', 'count']).round(2))
