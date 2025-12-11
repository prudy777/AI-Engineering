import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

x = np.array([[1000], [1500], [2000],[2500],[3000]])
y = np.array([10000, 20000,30000,40000, 50000])

model = LinearRegression()
model.fit(x,y)

x_test = np.array([[1400], [2300]])
predictions = model.predict(x_test)
y_pred = model.predict(x_test)
print("predictions: ", predictions)
mse = mean_squared_error(predictions, y_pred)
print("mse: ", mse)