import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score,confusion_matrix,f1_score, recall_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

rng = np.random.RandomState(42)
n=1000

hours_studied = rng.uniform(0, 12, n)
sleep_hours = rng.uniform(3,9, n)
attendance_rate = rng.uniform(50, 100, n)
previous_score = rng.uniform(40,100, n)
stress_level = rng.uniform(0, 10, n)
noise_logit = rng.normal(0,2.0, size=n)
logit = -10 + 0.7 * hours_studied + 0.4 * sleep_hours + 0.05*attendance_rate + 0.08*previous_score - 0.5*stress_level + noise_logit


prob_pass = 1 / (1 + np.exp(-logit))
passed = (rng.rand(n) < prob_pass).astype(int)

df = pd.DataFrame({
    "hours_studied": hours_studied,
    "sleep_hours": sleep_hours,
    "attendance_rate": attendance_rate,
    "previous_score": previous_score,
    "stress_level": stress_level,
    "passed": passed
})

print("✅ Dataset preview:")
print(df.head())
print("\nShape:", df.shape)
print(df["passed"].value_counts(normalize=True))

x = df[["hours_studied", "sleep_hours", "attendance_rate", "previous_score", "stress_level", "passed"]]
y = df["passed"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

model = LogisticRegression(max_iter=1000)
model.fit(x_train_scaled, y_train)

y_pred = model.predict(x_test_scaled)
y_prob = model.predict_proba(x_test_scaled)[:,1]

print("\n=== Performance Metrics ===")
acc = accuracy_score(y_test, y_pred)
prec= precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy : {acc:.3f}")
print(f"Precision: {prec:.3f}")
print(f"Recall   : {rec:.3f}")
print(f"F1 Score : {f1:.3f}")

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Fail (0)", "Pass (1)"], yticklabels=["Fail (0)", "Pass (1)"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

print("\nDetailed Report:\n")
print(classification_report(y_test, y_pred))

from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(x_train_scaled, y_train)
y_pred_knn = knn.predict(x_test_scaled)

print("\n KNN Performance:")
print(classification_report(y_test, y_pred_knn))
cm_knn = confusion_matrix(y_test, y_pred_knn)
print(cm_knn)

for k in [1,3, 5,7,9, 11]:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(x_train_scaled, y_train)
    acc = knn.score(x_test_scaled, y_test)
    print(f"k={k}: Test Accuracy: {acc: .3f}")

from sklearn.svm import SVC

svm = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True)
svm.fit(x_train_scaled, y_train)
y_pred_sum = svm.predict(x_test_scaled)

print("\n SVM Performance:")
print(classification_report(y_test, y_pred_sum))
cm_svm = confusion_matrix(y_test, y_pred_sum)
print(cm_svm)

from matplotlib.colors import ListedColormap

print("\n Decison Boundary Plots (using 2 Features): ")

featured_2d = ["hours_studied", "sleep_hours"]
x2 = df[featured_2d].values
y_all = df["passed"].values

x2_train,x2_test, y_all_train, y_all_test = train_test_split(x2, y_all, test_size=0.25, random_state=42,  stratify=y_all)

scaler2 = StandardScaler()
x2_train_scaled = scaler2.fit_transform(x2_train)
x2_test_scaled = scaler2.transform(x2_test)

log_clf = LogisticRegression(max_iter=1000)
log_clf.fit(x2_train_scaled, y_all_train)

knn_clf = KNeighborsClassifier(n_neighbors=5)
knn_clf.fit(x2_train_scaled, y_all_train)

svm_clf = SVC(kernel="rbf", C= 1.0, gamma="scale")
svm_clf.fit(x2_train_scaled, y_all_train)

def plot_decision_summary(clf, x, y, title, ax):
    x_min, x_max = x[:, 0].min() - 1, x[:, 0].max() + 1
    y_min, y_max = x[:, 1].min() - 1, x[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]
    z = clf.predict(grid)
    z = z.reshape(xx.shape)

    cmap_bg = ListedColormap(["#FFCCCC", "#CCCCFF"])
    cmap_pts = ListedColormap(["red", "blue"])

    ax.contourf(xx, yy, z, alpha=0.4 ,cmap = cmap_bg)

    ax.scatter(
        x[:, 0], x[:, 1],
        c=y, cmap = cmap_pts,
        edgecolors = "k", s= 20, alpha = 0.8
    )

    ax.set_xlabel("hours_studied (scaled)")
    ax.set_ylabel("sleep_hours (scaled)")
    ax.set_title(title)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

plot_decision_summary(log_clf, x2_train_scaled, y_all_train, "Logistic Regression", axes[0])
plot_decision_summary(knn_clf, x2_train_scaled, y_all_train, "KNN (k=5)", axes[1])
plot_decision_summary(svm_clf, x2_train_scaled, y_all_train, "SVM (RBF)", axes[2])

plt.tight_layout()
plt.show()
