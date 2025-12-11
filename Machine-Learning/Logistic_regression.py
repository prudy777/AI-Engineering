# ML Workflow Upgrade: Pipelines + Interactions + Scaling + Tuning + Solid Eval

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt

# 1) Create a slightly larger, realistic dataset
#    (hours studied helps; too little sleep hurts—nonlinear via interaction)
rng = np.random.RandomState(42)
n = 300
hours = rng.uniform(0, 12, size=n)
sleep  = rng.uniform(3, 9,  size=n)

# underlying logit with interaction term
logit = -5 + 0.7*hours + 0.35*sleep - 0.05*(hours*sleep)
p = 1 / (1 + np.exp(-logit))
y = (rng.uniform(0, 1, size=n) < p).astype(int)

df = pd.DataFrame({
    "hours_studied": hours,
    "sleep_hours": sleep,
    "passed": y
})

X = df[["hours_studied", "sleep_hours"]]
y = df["passed"]  # use a 1D Series for y

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 2) Build a Pipeline
#    - PolynomialFeatures to allow interactions (hours*sleep) and mild curvature
#    - StandardScaler so LR's regularization is well-behaved
#    - LogisticRegression with C tuned via grid search
pipe = Pipeline(steps=[
    ("poly", PolynomialFeatures(include_bias=False)),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, solver="lbfgs"))
])

# 3) Hyperparameter tuning with cross-validation
param_grid = {
    "poly__degree": [1, 2],          # linear vs linear+interactions/quadratic
    "clf__C": [0.1, 1.0, 3.0, 10.0]  # regularization strength
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    scoring="roc_auc",   # robust for probabilistic classifiers
    cv=cv,
    n_jobs=-1
)
grid.fit(X_train, y_train)

print("Best params:", grid.best_params_)
print("CV best ROC-AUC:", round(grid.best_score_, 4))

best_model = grid.best_estimator_

# 4) Evaluate on the hold-out test set
proba = best_model.predict_proba(X_test)[:, 1]
pred  = (proba >= 0.5).astype(int)

print("\n=== Test Metrics @ 0.5 threshold ===")
print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("Precision:", round(precision_score(y_test, pred), 4))
print("Recall:", round(recall_score(y_test, pred), 4))
print("F1:", round(f1_score(y_test, pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, proba), 4))
print("\nClassification Report:\n", classification_report(y_test, pred))

cm = confusion_matrix(y_test, pred)
print("Confusion Matrix:\n", cm)

# 5) Plot ROC curve
fpr, tpr, _ = roc_curve(y_test, proba)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label="ROC curve")
plt.plot([0,1], [0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Logistic Regression)")
plt.legend()
plt.grid(True)
plt.show()

# 6) Visualize decision boundary (2D) for interpretability
#    We'll fix a grid over hours vs sleep and color by predicted probability.
def plot_decision_surface(model, X, y, title):
    h_min, h_max = X["hours_studied"].min()-0.5, X["hours_studied"].max()+0.5
    s_min, s_max = X["sleep_hours"].min()-0.5,   X["sleep_hours"].max()+0.5
    xx, yy = np.meshgrid(
        np.linspace(h_min, h_max, 200),
        np.linspace(s_min, s_max, 200)
    )
    grid_df = pd.DataFrame({"hours_studied": xx.ravel(), "sleep_hours": yy.ravel()})
    zz = model.predict_proba(grid_df)[:, 1].reshape(xx.shape)

    plt.figure(figsize=(7,6))
    cs = plt.contourf(xx, yy, zz, levels=20, alpha=0.75)
    plt.colorbar(cs, label="P(pass)")
    # scatter actual points
    plt.scatter(X["hours_studied"], X["sleep_hours"], c=y, edgecolor="k")
    plt.xlabel("Hours Studied")
    plt.ylabel("Sleep Hours")
    plt.title(title)
    plt.grid(True)
    plt.show()

plot_decision_surface(best_model, X_train, y_train, "Decision Surface (Train)")
plot_decision_surface(best_model, X_test,  y_test,  "Decision Surface (Test)")

## ---------------------------------------------
# 7. Find the best threshold (for highest F1)
# ---------------------------------------------
from sklearn.metrics import precision_recall_curve, f1_score

# Get precision, recall, and thresholds for many cutoff points
precisions, recalls, thresholds = precision_recall_curve(y_test, proba)

# Compute F1 for each threshold
f1_scores = (2 * precisions * recalls) / (precisions + recalls + 1e-9)

# Find where F1 is largest
best_index = np.nanargmax(f1_scores)
best_threshold = thresholds[best_index]

print(f"\n🔍 Best threshold for F1: {best_threshold:.3f}")
print(f"Best F1 Score: {f1_scores[best_index]:.3f}")

# Apply the best threshold instead of 0.5
pred_best = (proba >= best_threshold).astype(int)

# Re-evaluate metrics
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

print("\n=== Metrics Using Best Threshold ===")
print("Accuracy :", round(accuracy_score(y_test, pred_best), 3))
print("Precision:", round(precision_score(y_test, pred_best), 3))
print("Recall   :", round(recall_score(y_test, pred_best), 3))
print("F1 Score :", round(f1_score(y_test, pred_best), 3))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred_best))


plt.figure(figsize=(6,4))
plt.plot(thresholds, f1_scores[:-1], color="blue")
plt.axvline(best_threshold, color="red", linestyle="--", label=f"Best = {best_threshold:.2f}")
plt.xlabel("Decision Threshold")
plt.ylabel("F1 Score")
plt.title("Finding the Best Threshold")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(6,4))
plt.plot(thresholds, f1_scores[:-1], color="blue")
plt.axvline(best_threshold, color="red", linestyle="--", label=f"Best = {best_threshold:.2f}")

