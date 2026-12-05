

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("expenses.csv")
print("\nDuplicate records after cleaning:")
print(df.duplicated().sum())

print("Original dataset shape:", df.shape)

# Step 1: Remove duplicate records
df = df.drop_duplicates()

# Step 2: Handle missing category
df["Category"] = df["Category"].fillna("Others")

# Step 3: Handle missing amount using median
df["Amount"] = df["Amount"].fillna(df["Amount"].median())

# Step 4: Convert amount to numeric
df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")

# Step 5: Check cleaned dataset
print("\nCLEANED DATASET:")
print(df)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nDuplicate records after cleaning:")
print(df.duplicated().sum())

print("\nCleaned dataset shape:", df.shape)

# Save cleaned dataset
df.to_csv("clean.csv", index=False)

print("\nCleaned dataset saved successfully!")

# --------------------------------
# CATEGORY-WISE EXPENSE ANALYSIS
# --------------------------------

category_expenses = df.groupby("Category")["Amount"].sum()

print("\nCATEGORY-WISE EXPENSE TOTALS:")
print(category_expenses)

# Calculate total expenses
total_expenses = df["Amount"].sum()

print("\nTOTAL EXPENSES:")
print(total_expenses)

# Find the highest spending category
highest_category = category_expenses.idxmax()

print("\nHIGHEST SPENDING CATEGORY:")
print(highest_category)

# --------------------------------
# EXPENSE VISUALIZATION
# --------------------------------

plt.figure(figsize=(10, 6))

category_expenses.plot(
    kind="bar",
    title="Category-wise Expense Analysis",
    xlabel="Expense Category",
    ylabel="Total Amount (₹)"
)

plt.xticks(rotation=45)
plt.tight_layout()

# Save chart
plt.savefig("expense_chart.png")

# Display chart
plt.show()

print("\nExpense chart saved successfully!")
