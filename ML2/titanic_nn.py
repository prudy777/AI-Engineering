import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.python.keras.metrics import accuracy


df = pd.read_csv("/Users/progressive/Downloads/AI Engineering/ML2/TITANIC.csv")
print("First 5 Rows:")
print(df.head())

print("\n Shape:", df.shape)
print("Columns: ", list(df.columns))

target_col = "Survived"
numerical_col = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
categorical_col = ["Sex", "Embarked"]
feature_col = numerical_col + categorical_col

df_model = df[feature_col + [target_col]].dropna()
print("\n Rows After Dropping Missing rows")
print("shape: ", df_model.shape)

x = df_model[feature_col]
y = df_model[target_col]
print("\n x shape:", x.shape)
print("y shape:", y.shape)

x = pd.get_dummies(x, columns = categorical_col, drop_first = True)
print("\n One Hot Encoder:")
print("x colums: ", list(x.columns))
print("x Head:")
print(x.head())

scaler = StandardScaler()
x[numerical_col] = scaler.fit_transform(x[numerical_col])
x= x.astype("float32")
print("\n After Scaling Numerical Features:")
print(x.head())

x_np = x.values
y_np = y.values

x_train, x_test, y_train, y_test = train_test_split(x_np, y_np, test_size = 0.2, random_state = 42,
                                                    stratify = y_np)

print("\n Train shape: ", x_train.shape, y_train.shape)
print("Test shape: ", x_test.shape, y_test.shape)

model = keras.Sequential([
    layers.Dense(64, activation = 'relu', input_shape=(x_train.shape[1],)),
    layers.Dense(32, activation = 'relu'),
    layers.Dense(1, activation = 'sigmoid'),
])
print("\n Model Summary:")
print(model.summary())

model.compile(
    optimizer = 'adam',
    loss = 'binary_crossentropy',
    metrics= ["accuracy"]
)

history = model.fit(
    x_train,
    y_train,
    validation_data=(x_test, y_test),
    epochs=10,
    batch_size=32,
    verbose = 1
)

# --- Make a prediction for a new passenger ---

# 1. Define the passenger's info in the same format as X
new_passenger = {
    "Pclass": 3,
    "Age": 25.0,
    "SibSp": 0,
    "Parch": 0,
    "Fare": 7.25,
    "Sex_male": 1.0,      # 1.0 = male, 0.0 = female
    "Embarked_Q": 0.0,
    "Embarked_S": 1.0     # 1.0 = embarked at S, 0.0 otherwise
}

# 2. Turn it into a one-row DataFrame
new_df = pd.DataFrame([new_passenger])

# 3. Scale the numeric columns using the SAME scaler
new_df[numerical_col] = scaler.transform(new_df[numerical_col])

# 4. Make sure everything is float32
new_df = new_df.astype("float32")

# 5. Use the model to predict probability
proba = model.predict(new_df)[0, 0]

print("\nPredicted survival probability:", proba)

# 6. Turn probability into a yes/no prediction
if proba >= 0.5:
    print("Model prediction: SURVIVED (1)")
else:
    print("Model prediction: DID NOT SURVIVE (0)")


import matplotlib.pyplot as plt

plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Test Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training Progress")
plt.legend()
plt.show()


