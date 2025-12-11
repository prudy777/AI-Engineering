import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------
# 1. Sample Data
# -----------------------------
data = {
    "area": [650, 800, 1000, 1200, 1500],
    "bedrooms": [1, 2, 2, 3, 3],
    "price": [70000, 85000, 95000, 112000, 150000]
}
df = pd.DataFrame(data)

# -----------------------------
# 2. Features and Target
# -----------------------------
X = df[['area', 'bedrooms']]
y = df['price']

# -----------------------------
# 3. Split into Train/Test
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)

# -----------------------------
# 4. Train Model
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# 5. Predictions
# -----------------------------
predictions = model.predict(X_test)

# -----------------------------
# 6. Evaluation
# -----------------------------
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

new_house = pd.DataFrame({'area': [1400], 'bedrooms': [3]})
predicted_price = model.predict(new_house)
print(f"example: ,{predicted_price}")

# -----------------------------
# 7. Visualization
# -----------------------------
import matplotlib
matplotlib.use('TkAgg')

plt.figure(figsize=(8,6))

# Plot all real data (blue)
plt.scatter(df['area'], df['price'], color='blue', s=100, label='Actual Prices')

# Plot predicted points (red, a bit bigger)
plt.scatter(X_test['area'], predictions, color='red', s=150, marker='x', label='Predicted Prices')

# Draw a line through the prediction trend
# Let's generate smooth area values to plot the fitted line
area_range = np.linspace(df['area'].min(), df['area'].max(), 100)
bedroom_mean = df['bedrooms'].mean()  # keep bedrooms roughly constant for the line
pred_line = model.predict(pd.DataFrame({'area': area_range, 'bedrooms': [bedroom_mean]*100}))
plt.plot(area_range, pred_line, color='green', linestyle='--', label='Regression Line')

# Add labels and title
plt.title("🏠 House Price Prediction (Linear Regression)")
plt.xlabel("Area (sq ft)")
plt.ylabel("Price ($)")
plt.legend()
plt.grid(True)

plt.show()

new_house = pd.DataFrame({'area': [1400], 'bedrooms': [3]})
predicted_price = model.predict(new_house)
print(predicted_price)
