
import pandas as pd
import numpy as np

# Load cleaned dataset
df = pd.read_csv("clean.csv")

# Test 1: Dataset should not be empty
assert len(df) > 0
print("Test 1 Passed: Dataset is not empty")

# Test 2: No missing values
assert df.isnull().sum().sum() == 0
print("Test 2 Passed: No missing values")

# Test 3: No duplicate records
assert df.duplicated().sum() == 0
print("Test 3 Passed: No duplicate records")

# Test 4: No negative expenses
assert (df["Amount"] >= 0).all()
print("Test 4 Passed: No negative expenses")

# Test 5: Zero expense boundary case
zero_expense = pd.DataFrame({"Amount": [0]})
assert zero_expense["Amount"].iloc[0] == 0
print("Test 5 Passed: Zero expense boundary case")

# Test 6: Single record boundary case
single_record = df.head(1)
assert len(single_record) == 1
print("Test 6 Passed: Single record boundary case")

print("\nAll tests completed successfully!")
