import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
from sklearn.datasets import make_classification

# ─── Generate a complex dataset ──────────────────────────────────────
X, y = make_classification(
    n_samples=1000, n_features=20, n_informative=10, n_redundant=5,
    n_classes=2, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ─── Single tree vs Random Forest ────────────────────────────────────
dt = DecisionTreeClassifier(random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42, oob_score=True)

dt.fit(X_train, y_train)
rf.fit(X_train, y_train)

print("─── Single Tree vs Random Forest ─────────")
print(f"{'':25s} {'Train':>8} {'Test':>8} {'CV-5':>8}")
for name, model in [('Decision Tree', dt), ('Random Forest (100)', rf)]:
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc  = accuracy_score(y_test,  model.predict(X_test))
    cv        = cross_val_score(model, X, y, cv=5).mean()
    print(f"  {name:23s} {train_acc:.4f}   {test_acc:.4f}   {cv:.4f}")

print(f"\nRandom Forest OOB Score: {rf.oob_score_:.4f}")

# ─── Effect of n_estimators ──────────────────────────────────────────
print("\n─── Impact of n_estimators ────────────────")
for n in [5, 10, 25, 50, 100, 200]:
    rf_n = RandomForestClassifier(n_estimators=n, random_state=42)
    rf_n.fit(X_train, y_train)
    acc = accuracy_score(y_test, rf_n.predict(X_test))
    print(f"  n_estimators={n:4d}  test_accuracy={acc:.4f}")

# ─── Feature importance ───────────────────────────────────────────────
print("\n─── Top 10 Feature Importances ────────────")
importances = rf.feature_importances_
feat_names = [f"feature_{i}" for i in range(X.shape[1])]
ranked = sorted(zip(feat_names, importances), key=lambda x: -x[1])
for feat, imp in ranked[:10]:
    bar = '█' * int(imp * 200)
    print(f"  {feat:12s} {imp:.4f} {bar}")

# ─── TODO: Try n_estimators=500 — does accuracy keep improving? ──────
# Also set max_depth=5 on both models — how does the gap change?