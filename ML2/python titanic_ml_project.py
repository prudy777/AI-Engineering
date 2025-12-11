import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def load_data(csv_path: str = "/Users/progressive/Downloads/AI Engineering/ML2/TITANIC.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    print("DATA LOADED")
    print(df.shape)
    print("Columns: ", list(df.columns))
    print("\n First 5 rows of data")
    print(df.head())
    return df


def basic_eda(df: pd.DataFrame) -> None:
    print("\nDATA BASIC EDA")
    print("\n Missing Values in Columns")
    print(df.isna().sum())

    print("\n By Survival Rates")
    print(df["Survived"].value_counts(normalize=True))

    print("\nSurvival rate by sex")
    print(df.groupby("Sex")["Survived"].mean())

    print("\nSurvival rate by CLass")
    print(df.groupby("Pclass")["Survived"].mean())


def build_preprocessor(numerical_features, categorical_features):
    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("Scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    return preprocessor


def train_logistic_regression(x_train, y_train, x_test, y_test, preprocessor) -> Pipeline:
    log_reg_clf = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])
    print("\n TRAINING LOGISTIC REGRESSION")
    log_reg_clf.fit(x_train, y_train)
    y_pred = log_reg_clf.predict(x_test)

    acc = accuracy_score(y_test, y_pred)
    print("\n ACCURACY: ", acc)

    print("\n CONFUSION MATRIX:")
    print(confusion_matrix(y_test, y_pred))

    print("\n CLASSIFICATION REPORT:")
    print(classification_report(y_test, y_pred))

    print("\n 5 FOLD CROSS VALIDATION ACCURACY:")
    cv_scores = cross_val_score(log_reg_clf, x_train, y_train, cv=5, scoring="accuracy")
    print("\n CV SCORE: ", cv_scores)
    print("\n MEAN: ", cv_scores.mean())

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Logistic Regression - Confusion Matrix")
    plt.tight_layout()
    plt.show()

    return log_reg_clf


def train_random_forest(x_train, y_train, x_test, y_test, preprocessor) -> Pipeline:
    rf_clf = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=200,
                                              random_state=42,
                                              class_weight="balanced"))
    ])

    print("\n TRAINING RANDOM FOREST")
    rf_clf.fit(x_train, y_train)
    y_pred = rf_clf.predict(x_test)

    print("\n ACCURACY: ", accuracy_score(y_test, y_pred))
    print("\n CONFUSION MATRIX: ")
    print(confusion_matrix(y_test, y_pred))
    print("\n CLASSIFICATION REPORT:")
    print(classification_report(y_test, y_pred))

    print("\n 5 FOLD CROSS VALIDATION ACCURACY:")
    csv_scores = cross_val_score(rf_clf, x_train, y_train, cv=5, scoring="accuracy")
    print("\n CV SCORE: ", csv_scores)
    print("\n MEAN: ", csv_scores.mean())

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Random Forest - Confusion Matrix")
    plt.tight_layout()
    plt.show()


def main():
    df = load_data()

    basic_eda(df)

    target = "Survived"

    numerical_features = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
    categorical_features = ["Sex", "Embarked"]
    df = df.dropna(subset= numerical_features + categorical_features+ [target])
    x = df[numerical_features + categorical_features]
    y = df[target]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    print("\n Train Size:", x_train.shape[0], "Test Size: ", x_test.shape[0])
    preprocessor = build_preprocessor(numerical_features, categorical_features)

    train_logistic_regression(x_train, y_train, x_test, y_test, preprocessor)

    train_random_forest(x_train, y_train, x_test, y_test, preprocessor)

    print("DONE")


if __name__ == "__main__":
    main()
