# Student Exam Marks Prediction

This project predicts a student’s exam marks based on the number of hours they study. It uses a **Linear Regression** model and sample data written directly in the Python code, so no CSV file is required.

## Features

- Creates a sample dataset with `study_hours` and `marks`
- Inspects the dataset and checks for missing or invalid values
- Splits the data into training and test sets
- Trains a Linear Regression model
- Evaluates the model using MAE, MSE, and R²
- Predicts marks for a new study-hours input

## Requirements

- Python 3
- pandas
- scikit-learn

Install the dependencies:

```bash
pip install pandas scikit-learn
```

## Run the project

Save the Python code as `student_marks_prediction.py`, then run:

```bash
python student_marks_prediction.py
```

## Make a prediction

Change the `new_hours` value in the script to the number of study hours you want to test. The program will print the estimated marks.

## Note

The dataset is sample data for demonstration. Model predictions depend on the quality and amount of data used for training.
