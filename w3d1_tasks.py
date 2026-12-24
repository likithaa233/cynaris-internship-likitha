import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 1. Load dataset & split
data = fetch_california_housing(as_frame=True)
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features (essential for fair Ridge & Lasso regularization)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge (alpha=1.0)": Ridge(alpha=1.0),
    "Lasso (alpha=0.1)": Lasso(alpha=0.1)
}

results = []

# Train, print coefficients, and evaluate
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    # Print coefficients for Linear Regression (Task 1)
    if name == "Linear Regression":
        coef_df = pd.DataFrame({
            "Feature": X.columns,
            "Coefficient": model.coef_
        })
        print("--- Linear Regression Coefficients ---")
        print(coef_df.to_string(index=False))
        print(f"Intercept: {model.intercept_:.4f}\n")
        
        # Save predictions for plotting (Task 2)
        lr_pred = y_pred

    # 2. Evaluate MSE, RMSE, MAE, R2
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results.append({
        "Model": name,
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "R2": round(r2, 4)
    })

# 3. Compare all 3 models in a results table
results_df = pd.DataFrame(results)
print("--- Model Comparison Results ---")
print(results_df.to_string(index=False))

# 2. Plot Predicted vs Actual & Residuals (for Linear Regression)
residuals = y_test - lr_pred

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Plot 1: Predicted vs Actual
axes[0].scatter(y_test, lr_pred, alpha=0.3, color="royalblue")
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
axes[0].set_xlabel("Actual Values")
axes[0].set_ylabel("Predicted Values")
axes[0].set_title("Linear Regression: Predicted vs Actual")

# Plot 2: Residuals vs Predicted
axes[1].scatter(lr_pred, residuals, alpha=0.3, color="darkorange")
axes[1].axhline(0, color="r", linestyle="--", lw=2)
axes[1].set_xlabel("Predicted Values")
axes[1].set_ylabel("Residuals (Actual - Predicted)")
axes[1].set_title("Linear Regression: Residual Plot")

plt.tight_layout()
plt.show()
