import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

data = {
    "hours_studied": [1, 3, 5, 7, 9],
    "sleep_hours": [8, 7, 6, 5, 4],
    "passed": [0, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

X = df[["hours_studied", "sleep_hours"]]
y = df[["passed"]]

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = LogisticRegression()
y = y.values.ravel()
model.fit(x_train,y_train)

predictions = model.predict(x_test)

accuracy=accuracy_score(y_test, predictions)
print("Accuracy:", accuracy)
print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))
print("Classification Report:\n", classification_report(y_test, predictions))

# -----------------------------
# 7. Visualize the relationship
# -----------------------------
plt.figure(figsize=(8,6))
plt.scatter(df['hours_studied'], df['passed'], color='blue', label='Actual Data')
x_values = np.linspace(0, 10, 100)
y_values = 1 / (1 + np.exp(-(model.intercept_[0] + model.coef_[0][0]*x_values + model.coef_[0][1]*5)))
plt.plot(x_values, y_values, color='red', label='S-Curve (Predicted Probability)')
plt.axhline(y=0.5, color='black', linestyle='--', label='Decision Boundary')
plt.xlabel("Hours Studied")
plt.ylabel("Probability of Passing")
plt.title("🎓 Student Exam Prediction (Logistic Regression)")
plt.legend()
plt.grid(True)
plt.show()




