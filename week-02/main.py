
import numpy as np
import matplotlib.pyplot as plt
import os

# --------------------------------
# 1. Study-time and quiz-mark data
# --------------------------------

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

print("STUDY-TIME STATISTICS")
print("---------------------")

# --------------------------------
# 2. Descriptive statistics
# --------------------------------

print("Mean:", np.mean(study_hours))
print("Median:", np.median(study_hours))
print("Population Variance:", np.var(study_hours))
print("Sample Variance:", np.var(study_hours, ddof=1))
print("Population Standard Deviation:", np.std(study_hours))
print("Sample Standard Deviation:", np.std(study_hours, ddof=1))

# --------------------------------
# 3. Dot product
# --------------------------------

vector_a = np.array([1, 2, 3])
vector_b = np.array([4, 5, 6])

dot_product = np.dot(vector_a, vector_b)

print("\nDOT PRODUCT")
print("Dot Product:", dot_product)

# --------------------------------
# 4. Covariance and correlation
# --------------------------------

covariance = np.cov(study_hours, quiz_marks)[0, 1]
correlation = np.corrcoef(study_hours, quiz_marks)[0, 1]

print("\nRELATIONSHIP BETWEEN STUDY HOURS AND MARKS")
print("Covariance:", covariance)
print("Correlation:", correlation)

# --------------------------------
# 5. Outlier analysis
# --------------------------------

outlier_hours = study_hours.copy()
outlier_hours[-1] = 25.0

print("\nOUTLIER ANALYSIS")
print("Original Mean:", np.mean(study_hours))
print("Outlier Mean:", np.mean(outlier_hours))
print("Original Median:", np.median(study_hours))
print("Outlier Median:", np.median(outlier_hours))
print("Original Variance:", np.var(study_hours))
print("Outlier Variance:", np.var(outlier_hours))

# --------------------------------
# 6. Constant vector test
# --------------------------------

constant_vector = np.array([5, 5, 5, 5, 5, 5, 5, 5])

print("\nCONSTANT VECTOR TEST")
print("Standard Deviation:", np.std(constant_vector))

if np.std(constant_vector) == 0:
    print("Correlation is undefined because standard deviation is zero.")
else:
    print("Correlation:", np.corrcoef(constant_vector, quiz_marks)[0, 1])

# --------------------------------
# 7. Gradient descent
# --------------------------------

# Standardize input and output for stable training
x = (study_hours - np.mean(study_hours)) / np.std(study_hours)
y = (quiz_marks - np.mean(quiz_marks)) / np.std(quiz_marks)

def gradient_descent(x, y, learning_rate, iterations=300):
    weight = 0.0
    bias = 0.0
    n = len(x)
    losses = []

    for i in range(iterations):
        predictions = weight * x + bias
        error = predictions - y

        loss = np.mean(error ** 2)
        losses.append(loss)

        dw = (2 / n) * np.sum(error * x)
        db = (2 / n) * np.sum(error)

        weight = weight - learning_rate * dw
        bias = bias - learning_rate * db

    return weight, bias, losses


print("\nGRADIENT DESCENT")

w1, b1, losses_001 = gradient_descent(x, y, 0.01)
w2, b2, losses_01 = gradient_descent(x, y, 0.1)

print("Learning Rate 0.01 - Final Loss:", losses_001[-1])
print("Learning Rate 0.1 - Final Loss:", losses_01[-1])

# --------------------------------
# 8. Plot loss against iteration
# --------------------------------

os.makedirs("outputs", exist_ok=True)

plt.figure(figsize=(8, 5))

plt.plot(losses_001, label="Learning Rate 0.01")
plt.plot(losses_01, label="Learning Rate 0.1")

plt.xlabel("Iterations")
plt.ylabel("Mean Squared Error Loss")
plt.title("Gradient Descent: Loss vs Iteration")
plt.legend()
plt.grid(True)

plt.savefig("outputs/loss_plot.png")
plt.show()

print("\nLoss graph saved in outputs/loss_plot.png")
