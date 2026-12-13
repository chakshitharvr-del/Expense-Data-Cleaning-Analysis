
# Week 02: Mathematics and Statistics for Machine Learning

## Project Overview
This project explores basic mathematics and statistics used in Machine Learning using Python and NumPy.

## Topics Covered
- Mean and median
- Population and sample variance
- Standard deviation
- Dot product
- Covariance and correlation
- Outlier analysis
- Gradient descent
- Learning rate comparison

## Tools and Libraries
- Python
- NumPy
- Matplotlib

## Files
- `main.py` – Independent statistics and gradient descent task.
- `lesson.py` – Reproduction of the Sheet 3 code walkthrough.
- `requirements.txt` – Required Python libraries.
- `outputs/loss_plot.png` – Gradient descent loss graph.

## How to Run

Install dependencies:

```bash
py -m pip install -r requirements.txt
```

Run the independent task:

```bash
py main.py
```

Run the walkthrough:

```bash
py lesson.py
```

## Learning Observation
A learning rate of 0.1 showed decreasing loss, while a learning rate of 1.1 caused the loss to increase. This demonstrates that an excessively high learning rate can make gradient descent unstable.

## Actual Results

### Study-Time Statistics
- Mean: 2.8125
- Median: 2.75
- Population Variance: 1.5586
- Sample Variance: 1.78125
- Population Standard Deviation: 1.2484
- Sample Standard Deviation: 1.3346

### Vector and Relationship Analysis
- Dot Product: 32
- Covariance: 21.3036
- Correlation: 0.995

The correlation indicates a strong positive linear relationship between study hours and quiz marks. It does not prove that study hours alone cause higher marks.

### Outlier Analysis
When the last study-hour value was changed from 5 to 25:
- Mean increased from 2.8125 to 5.3125.
- Median remained 2.75.
- Population variance increased from 1.5586 to 56.2461.

This shows that the mean and variance are sensitive to extreme values, while the median is more resistant.

### Constant Vector Test
The standard deviation was 0. Since there is no variation in a constant vector, its correlation is undefined.

### Gradient Descent
In main.py:
- Learning rate 0.01: Final loss = 0.009986
- Learning rate 0.1: Final loss = 0.009981

In lesson.py, learning rate 1.1 caused the loss to increase over iterations, demonstrating unstable gradient descent.

## Conclusion
This project helped me understand statistical measurements, vector operations, correlation, outlier effects, and how learning rates affect gradient descent.
