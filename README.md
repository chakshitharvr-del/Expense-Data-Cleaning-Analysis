# Expense Data Cleaning & Exploratory Analysis

## Project Overview
This project focuses on cleaning and analyzing expense data using Python. It uses Pandas and NumPy for data processing and Matplotlib for visualization.

## Technologies Used
- Python 3.13
- Pandas
- NumPy
- Matplotlib
- Jupyter Notebook

## Project Files
- `expenses.csv` – Original expense dataset
- `clean.csv` – Cleaned expense dataset
- `main.py` – Main data cleaning and analysis program
- `test_project.py` – Testing program
- `expense_chart.png` – Category-wise expense visualization

## Data Cleaning
The following operations were performed:
1. Removed duplicate records.
2. Handled missing categories using "Others".
3. Replaced missing expense amounts using the median.
4. Checked for remaining missing values and duplicates.

## Data Analysis
- Calculated category-wise expense totals.
- Calculated total expenses.
- Identified the highest spending category.
- Created a labelled bar chart.

## Testing
Six tests were performed, including normal and boundary cases. All six tests passed.

## How to Run

Install the required libraries:

```bash
py -m pip install pandas numpy matplotlib
```

Run the project:

```bash
py main.py
```

Run tests:

```bash
py test_project.py
```

## Output
The project generates a cleaned CSV file and a category-wise expense bar chart.
## Observations

- Food was the highest spending category in the sample dataset.
- Duplicate records were successfully removed.
- Missing expense amounts were replaced using the median value.
- Missing categories were replaced with "Others".
- The cleaned dataset contains no missing values or duplicate records.

## Limitations

- The dataset is fictional and contains only 15 records.
- Median imputation may not always represent the actual missing expense.
- The analysis focuses on basic descriptive statistics and does not include expense forecasting.
- The results may differ when applied to larger, real-world datasets.