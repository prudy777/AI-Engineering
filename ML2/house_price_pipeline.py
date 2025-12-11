import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV    
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score,mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

rng = np.random.RandomState(42)
n_samples = 500

area = rng.normal(loc=120 , scale=30, size=n_samples)  # in square meters
bedrooms = rng.randint(1, 6, size=n_samples)           # number of bedrooms
age_years = rng.randint(0, 50, size=n_samples)         # age of the house in years
cities = np.array(['Lagos', 'Abuja', 'Ibadan'])
city = rng.choice(cities, size=n_samples)              # city where the house is located
has_garden = rng.choice(['Yes','No'], size=n_samples)        # whether the house has a garden (0=no, 1=yes
base_price = (0.8 * area  + 10 * bedrooms + -0.5 * age_years)

city_effect = np.where(city == 'Lagos',40,
                       np.where(city == "Abuja",30,20))

garden_effect = np.where(has_garden == "Yes", 15, 0)
noise = rng.normal(loc=0, scale=20, size=n_samples)
price =base_price + city_effect + garden_effect + noise

df = pd.DataFrame({
    'Area': area,
    'Bedrooms': bedrooms,
    'Age_Years': age_years,
    'City': city,
    'Has_Garden': has_garden,
    'Price': price
})

print(df.head())
print("\n Database Shape: ", df.shape)

x = df [["Area", "Bedrooms", "Age_Years", "City", "Has_Garden"]]
y = df["Price"]

x_train ,x_test, y_train, y_test = train_test_split(x,y,test_size=0.2, random_state=42)
print("\n Training Rows: ")

numerical_features = ["Area", "Bedrooms", "Age_Years"]
categorical_features = ["City", "Has_Garden"]

numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy='mean')),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy='most_frequent')),
    ("onehot", OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

model = Pipeline(steps=[
    ("Preprocessor", preprocessor),
    ("Regressor", LinearRegression())
])

model.fit(x_train, y_train)

y_train_pred = model.predict(x_train)
y_test_pred = model.predict(x_test)

print("\n Training Set Performance:")
train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

train_mae = mean_absolute_error(y_train, y_train_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)

train_rmse = np.sqrt(train_mse)
test_rmse = np.sqrt(test_mse)

train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

comparison = pd.DataFrame({
    "Actual Price": y_test[:10].values,
    "predicted Price": y_test_pred[:10]
})

print("\nTraining Set Performance:")
print("RMSE:", round(train_rmse, 2))
print("MAE :", round(train_mae, 2))
print("R^2 :", round(train_r2, 3))

print("\nTest Set Performance:")
print("RMSE:", round(test_rmse, 2))
print("MAE :", round(test_mae, 2))
print("R^2 :", round(test_r2, 3))

print("\nFirst 10 actual vs predicted prices:")
print(comparison)

print("\n========== RANDOM FOREST MODEL ==========")
rf_model = Pipeline(steps =[
    ("Preprocessor", preprocessor),
    ("Regressor", RandomForestRegressor(n_estimators=200, max_depth=8, max_features="sqrt",  min_samples_leaf=5, random_state=42))
])

rf_model.fit(x_train, y_train)
y_train_pred_rf = rf_model.predict(x_train)
y_test_pred_rf = rf_model.predict(x_test)

print("\n Reg Forest Training Set Performance:")
train_mse_rf = mean_squared_error(y_train, y_train_pred_rf)
test_mse_rf = mean_squared_error(y_test, y_test_pred_rf)

train_mae_rf = mean_absolute_error(y_train, y_train_pred_rf)
test_mae_rf = mean_absolute_error(y_test, y_test_pred_rf)

train_rmse_rf = np.sqrt(train_mse_rf)
test_rmse_rf = np.sqrt(test_mse_rf)

train_r2_rf = r2_score(y_train, y_train_pred_rf)
test_r2_rf = r2_score(y_test, y_test_pred_rf)

print("Train RMSE:", round(train_rmse_rf,2),
      "| Test RMSE:", round(test_rmse_rf,2))
print("Train R²:", round(train_r2_rf,3),
      "| Test R²:", round(test_r2_rf,3))

print("\n========== RANDOM FOREST (GRID SEARCH) ==========\n")

rf_pipe = Pipeline(steps=[
    ("Preprocessor", preprocessor),
    ("Regressor", RandomForestRegressor(random_state=42))
])

param_grid = {
    "Regressor__n_estimators": [100,200],
    "Regressor__max_depth": [None, 6, 10],
    "Regressor__min_samples_leaf":[1,3,5]
}

rf_grid =GridSearchCV(
    estimator=rf_pipe,
    param_grid=param_grid,
    scoring="r2",
    cv=5,
    n_jobs=-1
)

rf_grid.fit(x_train,y_train)


print("Best params from RF GridSearch:", rf_grid.best_params_)
print("Best CV R²:", round(rf_grid.best_score_, 3))

best_rf = rf_grid.best_estimator_

y_train_pred_rf = best_rf.predict(x_train)
y_test_pred_rf = best_rf.predict(x_test)


train_rmse_rf = np.sqrt(mean_squared_error(y_train, y_train_pred_rf))
test_rmse_rf = np.sqrt(mean_squared_error(y_test, y_test_pred_rf))
train_mae_rf = mean_absolute_error(y_train,y_train_pred_rf)
test_mae_rf = mean_absolute_error(y_test, y_test_pred_rf)
train_r2_rf = r2_score(y_train, y_train_pred_rf)
test_r2_rf = r2_score(y_test,y_test_pred_rf)

print("\nRandom Forest (TUNED) Performance:")
print("Train RMSE:", round(train_rmse_rf, 2), "| Test RMSE:", round(test_rmse_rf, 2))
print("Train MAE :", round(train_mae_rf, 2),  "| Test MAE :", round(test_mae_rf, 2))
print("Train R²  :", round(train_r2_rf, 3),   "| Test R²  :", round(test_r2_rf, 3))
