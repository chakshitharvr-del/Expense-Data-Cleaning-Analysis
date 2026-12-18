
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Load built-in Wine dataset
wine = load_wine()
X = wine.data
y = wine.target

# Split into training, validation and held-out test sets
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# Define classifiers with scaling inside pipelines
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000))
    ]),
    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=5))
    ]),
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC())
    ])
}

# Train and compare validation accuracy
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)
    accuracy = accuracy_score(y_val, predictions)

    results.append({
        "Model": name,
        "Validation Accuracy": accuracy
    })

    print(f"{name}: {accuracy:.4f}")

# Select model using validation results
results_df = pd.DataFrame(results)
best_name = results_df.loc[
    results_df["Validation Accuracy"].idxmax(), "Model"
]

best_model = models[best_name]

# Evaluate selected model only on held-out test data
test_predictions = best_model.predict(X_test)
test_accuracy = accuracy_score(y_test, test_predictions)

print("\nSelected Model:", best_name)
print("Held-out Test Accuracy:", round(test_accuracy, 4))
print("\nClassification Report:")
print(classification_report(
    y_test, test_predictions, target_names=wine.target_names
))

# Save results
results_df.to_csv("outputs/classification_results.csv", index=False)

plt.figure(figsize=(8, 5))
plt.bar(results_df["Model"], results_df["Validation Accuracy"])
plt.ylabel("Validation Accuracy")
plt.title("Wine Classification Model Comparison")
plt.ylim(0, 1.05)
plt.tight_layout()
plt.savefig("outputs/classification_results.png")
plt.close()

print("\nClassification results saved successfully.")

