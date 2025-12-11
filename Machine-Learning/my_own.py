import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

rng = np.random.RandomState(42)
n = 500
study = rng.uniform(0,12, size =n)
sleep = rng.uniform(3, 9, size=n)

logit = -5 + 0.7* study + 0.40 * sleep - 0.1*(study*sleep)
p= 1/(1 + np.exp(-logit))
y = (rng.uniform(0, 1, size=n) < p).astype(int)

df = pd.DataFrame({
    "hours_studied": study,
    "sleep_hours": sleep,
    "passed": y
})

x= df[["hours_studied", "sleep_hours"]]
y = df["passed"]

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.25, random_state= 42, stratify=y)

pipe = Pipeline(steps = [
    ("poly", PolynomialFeatures(include_bias=False)),
    ("scaler", StandardScaler()), 
    ("clf", LogisticRegression(max_iter=1000, solver="lbfgs"))
])

param_grid = {
    "poly__degree": [1, 2],
    "clf__C": [0.1, 1.0, 3.0, 10.0]
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1)

grid.fit(x_train, y_train)

print("Best parameters found: ", grid.best_params_)
print("Best ROC AUC: ", round(grid.best_score_, 4))

best_model = grid.best_estimator_


proba = best_model.predict_proba(x_test)[:, 1]
pred  = (proba >= 0.5).astype(int)

print("\n=== Test Metrics @ 0.5 threshold ===")
print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("Precision:", round(precision_score(y_test, pred), 4))
print("Recall:", round(recall_score(y_test, pred), 4))
print("F1:", round(f1_score(y_test, pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, proba), 4))
print("\nClassification Report:\n", classification_report(y_test, pred))

print("\n=== Test Metrics @ 0.5 threshold ===")
acc_05 = accuracy_score(y_test, pred)
prec_05 = precision_score(y_test, pred, zero_division=0)
rec_05 = recall_score(y_test, pred, zero_division=0)
f1_05 = f1_score(y_test, pred, zero_division=0)
roc_test = roc_auc_score(y_test, proba)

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

thresholds = np.linspace(0,1.0,60)
precisions = []
recalls = []
f1s =[]

for th in thresholds:
    y_pred_th = (proba >= th).astype(int)
    p = precision_score(y_test, y_pred_th, zero_division= 0)
    r = recall_score(y_test, y_pred_th, zero_division= 0)
    f = f1_score(y_test,y_pred_th, zero_division= 0)
    precisions.append(p)
    recalls.append(r)
    f1s.append(f)
    

best_idx = int(np.argmax(f1s))  
best_th= thresholds[best_idx]
best_prec = precisions[best_idx]
best_rec = recalls[best_idx]
best_f1 = f1s[best_idx]



print("\n=== Threshold Sweep Results ===")
print("Best threshold by F1:", round(best_th, 3))
print("Precision @best:", round(best_prec, 4))
print("Recall    @best:", round(best_rec, 4))
print("F1        @best:", round(best_f1, 4))


plt.figure(figsize=(7, 5))
plt.plot(thresholds, precisions, label="Precision")
plt.plot(thresholds, recalls, label="Recall")
plt.plot(thresholds, f1s, label="F1")
plt.axvline(best_th, color="black", linestyle="--", label=f"best th = {best_th:.2f}")
plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("Precision / Recall / F1 vs Threshold")
plt.legend()
plt.grid(True)
plt.show()

# ------------------------------------------------
# 7) COMPARE 0.50 vs BEST THRESHOLD
# ------------------------------------------------
print("\n=== Compare 0.50 vs Best Threshold ===")
print("0.50 →  Precision:", round(prec_05, 4),
      "Recall:", round(rec_05, 4),
      "F1:", round(f1_05, 4))

print(f"{best_th:.2f} → Precision:", round(best_prec, 4),
      "Recall:", round(best_rec, 4),
      "F1:", round(best_f1, 4))

if best_f1 > f1_05:
        print("Best-threshold F1 is HIGHER than 0.50 F1 → better for balanced performance.")
else:
          print("0.50 F1 is fine here.")

pred_best = (proba >= best_th).astype(int)
cm_best = confusion_matrix(y_test, pred_best)
print("\nConfusion Matrix @ best threshold:\n", cm_best)


