import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, accuracy_score)
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler

# ─── Load dataset ────────────────────────────────────────────────────
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target  # 0 = malignant, 1 = benign

print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
print(f"Class balance — Malignant: {(y==0).sum()}, Benign: {(y==1).sum()}")

# ─── Preprocess & train ──────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
model.fit(X_train_s, y_train)

# ─── Evaluate ────────────────────────────────────────────────────────
y_pred = model.predict(X_test_s)
y_prob = model.predict_proba(X_test_s)[:, 1]

print(f"\nAccuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_prob):.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Malignant', 'Benign']))

# ─── Top influential features ────────────────────────────────────────
coef_df = pd.DataFrame({'feature': data.feature_names, 'coef': model.coef_[0]})
coef_df = coef_df.reindex(coef_df.coef.abs().sort_values(ascending=False).index)
print("\nTop 5 most influential features:")
print(coef_df.head())

# ─── TODO: Change C (regularisation strength) and observe effect ─────
# C=0.01 → heavy regularisation, C=100 → minimal regularisation
# Also try solver='liblinear' or 'saga' for large datasets