
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Synthetic numerical dataset
X = np.array([
    [1], [2], [3], [4], [5],
    [6], [7], [8], [9], [10],
    [11], [12], [13], [14], [15],
    [16], [17], [18], [19], [20]
])

y = np.array([
    3, 5, 8, 12, 17,
    23, 30, 38, 47, 57,
    68, 80, 93, 107, 122,
    138, 155, 173, 192, 212
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Define regression models
models = {
    "Dummy Regressor": DummyRegressor(strategy="mean"),

    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Polynomial Regression": Pipeline([
        ("polynomial", PolynomialFeatures(degree=2)),
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])
}

results = []

# Train and evaluate
for name, model in models.items():
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MSE": mse,
        "R2 Score": r2
    })

    print(f"\n{name}")
    print("MSE:", round(mse, 3))
    print("R2 Score:", round(r2, 3))

# Save results
results_df = pd.DataFrame(results)
results_df.to_csv("outputs/regression_results.csv", index=False)

# Plot comparison
plt.figure(figsize=(8, 5))
plt.bar(results_df["Model"], results_df["MSE"])
plt.ylabel("Mean Squared Error")
plt.title("Regression Model Comparison")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("outputs/regression_results.png")
plt.close()

print("\nRegression results saved successfully.")
