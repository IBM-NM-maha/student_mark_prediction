import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Sample data created directly in the program
data = {
    "study_hours": [1, 2, 2.5, 3, 4, 5, 6, 7, 8, 9],
    "marks":       [20, 25, 30, 35, 45, 50, 60, 65, 75, 85],
}
df = pd.DataFrame(data)

# Inspect the dataset
print("First rows:")
print(df.head())
print("\nDataset information:")
print(df.info())
print("\nSummary statistics:")
print(df.describe())

# Check for missing and invalid values
print("\nMissing values:")
print(df.isnull().sum())

invalid = df[
    (df["study_hours"] < 0) |
    (df["marks"] < 0) |
    (df["marks"] > 100)
]
print("\nInvalid rows:")
print(invalid if not invalid.empty else "None")

# Use study_hours as X and marks as y
X = df[["study_hours"]]
y = df["marks"]

# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate on the test set
y_pred = model.predict(X_test)
print("\nEvaluation:")
print(f"MAE:  {mean_absolute_error(y_test, y_pred):.2f}")
print(f"MSE:  {mean_squared_error(y_test, y_pred):.2f}")
print(f"R²:   {r2_score(y_test, y_pred):.2f}")

# Predict marks for a new number of study hours
new_hours = 6.5
predicted_marks = model.predict(pd.DataFrame({"study_hours": [new_hours]}))[0]
print(f"\nPredicted marks for {new_hours} study hours: {predicted_marks:.2f}")