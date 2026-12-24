import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.datasets import load_wine

# ─── Load dataset ────────────────────────────────────────────────────
data = load_wine()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target
print(f"Wine Dataset: {X.shape[0]} samples, {X.shape[1]} features, {len(np.unique(y))} classes")
print(f"Class distribution: {np.bincount(y)}")

# ─── Preprocess ──────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ─── Define classifiers ──────────────────────────────────────────────
classifiers = {
    'Logistic Regression': LogisticRegression(max_iter=2000),
    'Decision Tree':       DecisionTreeClassifier(max_depth=5, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM (RBF kernel)':    SVC(kernel='rbf', C=10, gamma='scale', probability=True),
    'KNN (k=5)':           KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes':         GaussianNB(),
}

print(f"\n{'Algorithm':22s} {'Test Acc':>10} {'F1 (macro)':>12} {'CV-5 mean':>12} {'CV-5 std':>10}")
print('-' * 70)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []
for name, clf in classifiers.items():
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)
    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average='macro')
    scores = cross_val_score(clf, scaler.fit_transform(X), y, cv=cv, scoring='accuracy')
    results.append((name, acc, f1, scores.mean(), scores.std()))
    print(f"{name:22s} {acc:10.4f} {f1:12.4f} {scores.mean():12.4f} {scores.std():10.4f}")

best = max(results, key=lambda x: x[3])
print(f"\n✅ Best by CV: {best[0]} (CV mean = {best[3]:.4f})")

# ─── KNN: find optimal K ─────────────────────────────────────────────
print("\n─── KNN: Effect of K ─────────────────────")
for k in [1, 3, 5, 7, 11, 15, 21]:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_s, y_train)
    acc = accuracy_score(y_test, knn.predict(X_test_s))
    print(f"  K={k:3d}  test_acc={acc:.4f}")

# ─── TODO: Increase SVM C to 100 — does it overfit? ─────────────────
# Try kernel='linear' on SVM — is it competitive?