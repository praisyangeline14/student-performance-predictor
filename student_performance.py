# ============================================================
#  Student Performance Predictor
#  Predicts whether a student will Pass or Fail based on
#  study habits, attendance, and other factors.
#  Author: Angeline Praisy
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


# ── 1. CREATE SAMPLE DATASET ─────────────────────────────────
# In a real project you'd load a CSV: pd.read_csv("data.csv")
# Here we generate realistic sample data so the script runs instantly.

np.random.seed(42)
n = 300

data = pd.DataFrame({
    "study_hours_per_day":  np.round(np.random.uniform(0.5, 8.0, n), 1),
    "attendance_percent":   np.round(np.random.uniform(40, 100, n), 1),
    "sleep_hours":          np.round(np.random.uniform(4, 10, n), 1),
    "previous_score":       np.round(np.random.uniform(30, 100, n), 1),
    "extracurricular":      np.random.randint(0, 2, n),   # 0 = No, 1 = Yes
    "internet_access":      np.random.randint(0, 2, n),   # 0 = No, 1 = Yes
})

# Create target: Pass (1) / Fail (0)
# Logic: weighted score based on key factors
score = (
    data["study_hours_per_day"] * 4 +
    data["attendance_percent"] * 0.3 +
    data["previous_score"] * 0.4 +
    data["sleep_hours"] * 1.5 +
    data["extracurricular"] * 3
)
data["result"] = (score > score.median()).astype(int)  # 1 = Pass, 0 = Fail

print("=" * 55)
print("   STUDENT PERFORMANCE PREDICTOR")
print("=" * 55)


# ── 2. EXPLORE THE DATA ───────────────────────────────────────
print("\n Dataset Shape:", data.shape)
print("\nFirst 5 rows:")
print(data.head())

print("\nClass Distribution:")
counts = data["result"].value_counts()
print(f"  Pass (1): {counts[1]}  |  Fail (0): {counts[0]}")

print("\nBasic Statistics:")
print(data.describe().round(2))


# ── 3. VISUALIZATIONS ────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle("Student Performance — Exploratory Data Analysis",
             fontsize=14, fontweight="bold")

# (a) Pass vs Fail count
axes[0, 0].bar(["Fail", "Pass"], [counts[0], counts[1]],
               color=["#E74C3C", "#2ECC71"], edgecolor="black")
axes[0, 0].set_title("Pass vs Fail Distribution")
axes[0, 0].set_ylabel("Number of Students")

# (b) Study hours vs Result
axes[0, 1].boxplot(
    [data[data["result"] == 0]["study_hours_per_day"],
     data[data["result"] == 1]["study_hours_per_day"]],
    labels=["Fail", "Pass"])
axes[0, 1].set_title("Study Hours by Result")
axes[0, 1].set_ylabel("Study Hours / Day")

# (c) Attendance vs Result
axes[1, 0].boxplot(
    [data[data["result"] == 0]["attendance_percent"],
     data[data["result"] == 1]["attendance_percent"]],
    labels=["Fail", "Pass"])
axes[1, 0].set_title("Attendance % by Result")
axes[1, 0].set_ylabel("Attendance (%)")

# (d) Correlation heatmap
corr = data.corr()
im = axes[1, 1].imshow(corr, cmap="coolwarm", aspect="auto")
axes[1, 1].set_xticks(range(len(corr.columns)))
axes[1, 1].set_yticks(range(len(corr.columns)))
axes[1, 1].set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
axes[1, 1].set_yticklabels(corr.columns, fontsize=8)
axes[1, 1].set_title("Feature Correlation Heatmap")
plt.colorbar(im, ax=axes[1, 1])

plt.tight_layout()
plt.savefig("eda_plots.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n EDA plots saved as 'eda_plots.png'")


# ── 4. PREPARE DATA ───────────────────────────────────────────
X = data.drop("result", axis=1)
y = data["result"]

# Split: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features (important for Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"\n Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")


# ── 5. TRAIN MODEL ────────────────────────────────────────────
model = LogisticRegression(random_state=42, max_iter=200)
model.fit(X_train_scaled, y_train)
print("\n Model trained successfully!")


# ── 6. EVALUATE MODEL ─────────────────────────────────────────
y_pred = model.predict(X_test_scaled)
acc    = accuracy_score(y_test, y_pred)

print("\n" + "=" * 55)
print(f"  Model Accuracy: {acc * 100:.2f}%")
print("=" * 55)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Fail", "Pass"]))

# Confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Fail", "Pass"],
            yticklabels=["Fail", "Pass"])
plt.title("Confusion Matrix", fontweight="bold")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("Confusion matrix saved as 'confusion_matrix.png'")


# ── 7. FEATURE IMPORTANCE ─────────────────────────────────────
feat_importance = pd.Series(
    np.abs(model.coef_[0]), index=X.columns).sort_values(ascending=True)

plt.figure(figsize=(8, 5))
feat_importance.plot(kind="barh", color="#3498DB", edgecolor="black")
plt.title("Feature Importance (Logistic Regression Coefficients)",
          fontweight="bold")
plt.xlabel("Absolute Coefficient Value")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()
print(" Feature importance plot saved as 'feature_importance.png'")


# ── 8. PREDICT ON NEW STUDENT ─────────────────────────────────
print("\n" + "=" * 55)
print("  PREDICT A NEW STUDENT")
print("=" * 55)

# Example student data — change these values to test!
new_student = pd.DataFrame([{
    "study_hours_per_day": 5.0,
    "attendance_percent":  85.0,
    "sleep_hours":         7.0,
    "previous_score":      72.0,
    "extracurricular":     1,
    "internet_access":     1
}])

new_scaled   = scaler.transform(new_student)
prediction   = model.predict(new_scaled)[0]
probability  = model.predict_proba(new_scaled)[0]

print("\nStudent Input:")
for col, val in new_student.iloc[0].items():
    print(f"  {col:<25}: {val}")

print(f"\n Prediction  : {'PASS' if prediction == 1 else 'FAIL'}")
print(f"   Pass Probability : {probability[1] * 100:.1f}%")
print(f"   Fail Probability : {probability[0] * 100:.1f}%")
print("\n" + "=" * 55)
print("  Done! Check the saved PNG files for visuals.")
print("=" * 55)
