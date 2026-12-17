# Student-Performance-Prediction-
import pandas as pd
from sklearn.linear_model import LinearRegression

# Sample student dataset
data = {
    'study_hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'attendance': [50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
    'previous_marks': [40, 45, 50, 55, 60, 65, 70, 75, 80, 85],
    'marks': [35, 40, 45, 50, 55, 60, 70, 75, 85, 90]
}

df = pd.DataFrame(data)

# Input and output
X = df[['study_hours', 'attendance', 'previous_marks']]
y = df['marks']

# Train model
model = LinearRegression()
model.fit(X, y)

print("STUDENT PERFORMANCE PREDICTION")

# Get student details
hours = float(input("Enter study hours per day: "))
attendance = float(input("Enter attendance percentage: "))
previous = float(input("Enter previous marks: "))

# Predict marks
prediction = model.predict([[hours, attendance, previous]])

print("Predicted Student Marks:",
      round(prediction[0], 2))
