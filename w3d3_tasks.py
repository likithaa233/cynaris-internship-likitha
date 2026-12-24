import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score
from sklearn.datasets import load_iris

# ─── Load Iris dataset ────────────────────────────────────────────────
data = load_iris()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target
classes = data.target_names

print("Iris Dataset Overview")
print(f"Samples: {X.shape[0]}, Features: {X.shape[1]}")
print(f"Classes: {list(classes)}")
print(f"\nFeature stats:")
print(X.describe().round(2))

# ─── Train & compare tree depths ─────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n─── Effect of max_depth ──────────────────")
for depth in [1, 2, 3, 5, None]:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, tree.predict(X_train))
    test_acc  = accuracy_score(y_test,  tree.predict(X_test))
    cv_scores = cross_val_score(tree, X, y, cv=5)
    label = str(depth) if depth else 'None (full)'
    print(f"  depth={label:8s}  train={train_acc:.3f}  test={test_acc:.3f}  cv={cv_scores.mean():.3f}±{cv_scores.std():.3f}")

# ─── Best tree: visualise rules ───────────────────────────────────────
best_tree = DecisionTreeClassifier(max_depth=3, random_state=42)
best_tree.fit(X_train, y_train)
print("\n─── Decision Rules (depth=3) ─────────────")
print(export_text(best_tree, feature_names=list(data.feature_names)))

# ─── Feature importance ───────────────────────────────────────────────
print("─── Feature Importances ──────────────────")
for feat, imp in sorted(zip(data.feature_names, best_tree.feature_importances_), key=lambda x: -x[1]):
    bar = '█' * int(imp * 40)
    print(f"  {feat:28s} {imp:.4f} {bar}")

# ─── TODO: Try criterion='entropy' instead of 'gini' ─────────────────
# Also experiment with min_samples_leaf=5 or min_samples_split=10
