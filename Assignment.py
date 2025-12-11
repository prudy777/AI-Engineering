import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

# ----------------------------------------------------
# 1️⃣ Generate simple student data (same idea as before)
# ----------------------------------------------------
rng = np.random.RandomState(42)
n = 250
hours = rng.uniform(0, 12, size=n)
sleep = rng.uniform(3, 9, size=n)

# Hidden rule (more hours + decent sleep helps)
logit = -5 + 0.7*hours + 0.35*sleep - 0.05*(hours*sleep)
p = 1 / (1 + np.exp(-logit))
y = (rng.uniform(0, 1, size=n) < p).astype(int)

df = pd.DataFrame({
    "hours_studied": hours,
    "sleep_hours": sleep,
    "passed": y
})

X = df[["hours_studied", "sleep_hours"]]
y = df["passed"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# ----------------------------------------------------
# 2️⃣ Train a simple logistic regression model
# ----------------------------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]

# ----------------------------------------------------
# 3️⃣ Function to compute metrics at any threshold
# ----------------------------------------------------
def compute_metrics(threshold):
    pred = (proba >= threshold).astype(int)
    precision = precision_score(y_test, pred, zero_division=0)
    recall = recall_score(y_test, pred, zero_division=0)
    f1 = f1_score(y_test, pred, zero_division=0)
    cm = confusion_matrix(y_test, pred)
    return precision, recall, f1, cm

# ----------------------------------------------------
# 4️⃣ Draw metrics dynamically for different thresholds
# ----------------------------------------------------
thresholds = np.linspace(0, 1, 50)
precisions, recalls, f1s = [], [], []

for t in thresholds:
    p, r, f1, _ = compute_metrics(t)
    precisions.append(p)
    recalls.append(r)
    f1s.append(f1)

plt.figure(figsize=(8,6))
plt.plot(thresholds, precisions, label="Precision", color="blue")
plt.plot(thresholds, recalls, label="Recall", color="green")
plt.plot(thresholds, f1s, label="F1 Score", color="red")
plt.xlabel("Decision Threshold")
plt.ylabel("Metric Value")
plt.title("Precision, Recall, and F1 vs Threshold")
plt.legend()
plt.grid(True)
plt.show()

# ----------------------------------------------------
# 5️⃣ Let’s print the best threshold for F1
# ----------------------------------------------------
best_idx = np.argmax(f1s)
best_thr = thresholds[best_idx]
print(f"\n🎯 Best threshold for F1: {best_thr:.3f}")
print(f"Precision: {precisions[best_idx]:.3f}")
print(f"Recall: {recalls[best_idx]:.3f}")
print(f"F1: {f1s[best_idx]:.3f}")
