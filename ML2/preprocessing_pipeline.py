import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report



data = {
    "Name": ["Alice", "Bob", "Charlie", "David", "Eva"],
    "Age": [25, None, 35, 40, None],       # some missing ages (None means blank)
    "Gender": ["Female", "Male", "Male", "Male", "Female"],
    "Income": [50000, 60000, 80000, None, 70000],  # missing income for David
    "City": ["Lagos", "Abuja", "Lagos", "Abuja", "Lagos"],
    "Bought_Product": [1, 0, 1, 0, 1]      # this is our label (1=yes, 0=no)
}


df = pd.DataFrame(data)
print("Our Starting Data:")
print(df)


x = df[["Age", "Gender", "Income", "City"]]
y = df["Bought_Product"]

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.4, random_state=42)

print("Traing Rows: ")
print(x_train)
print("Testing Rows: ")
print(x_test)

numerical_features =["Age", "Income"]
categorical_features = ["Gender", "City"]

numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers= [
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

x_train_processed = preprocessor.fit_transform(x_train)
x_test_processed = preprocessor.transform(x_test)

print("\nProcessed Training Features:")
print(x_train_processed.toarray() if hasattr(x_train_processed, "toarray") else x_train_processed)

onehot = preprocessor.named_transformers_['cat']['onehot']
encoded_columns = onehot.get_feature_names_out(categorical_features)

all_features = list(numerical_features) + list(encoded_columns)
print("\nFeature Names After Preprocessing:")
print(all_features)

model =Pipeline(steps=[
    ("prep", preprocessor),
    ("classifier", LogisticRegression())
])

model.fit(x_train, y_train)

y_train_pred = model.predict(x_train)
y_test_pred= model.predict(x_test)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print("Train accuracy:", round(train_acc, 4))
print("Test accuracy :", round(test_acc, 4))
print("/nClassification Report On test data: ", classification_report(y_test, y_test_pred, zero_division=0))

y_test_proba = model.predict_proba(x_test)[:,1]
print ("\nPredicted Probabilities for Test Data:")
print(y_test_proba)