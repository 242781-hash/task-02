"""
Project 2: Data Classification Using AI
DecodeLabs — Industrial Training Kit (Batch 2026)

Goal: Build a basic classification model using a small dataset (Iris).
Pipeline (IPO Framework):
    INPUT   -> Load Iris dataset, understand it, scale features
    PROCESS -> Train/test split, K-Nearest Neighbors (KNN) algorithm
    OUTPUT  -> Confusion Matrix, Accuracy, Precision, Recall, F1 Score
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    classification_report,
    f1_score,
    ConfusionMatrixDisplay,
)

RANDOM_STATE = 42

# --------------------------------------------------------------------------
# STEP 1 — INPUT: Load and understand the dataset
# --------------------------------------------------------------------------
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name="species")
class_names = iris.target_names  # ['setosa', 'versicolor', 'virginica']

print("=" * 60)
print("STEP 1: DATASET OVERVIEW (Iris Benchmark)")
print("=" * 60)
print(f"Samples: {X.shape[0]}  |  Features: {X.shape[1]}  |  Classes: {len(class_names)}")
print(f"Class names: {list(class_names)}")
print("\nFirst 5 rows:")
print(X.head())
print("\nClass balance:")
print(y.value_counts().rename(index=dict(enumerate(class_names))))
print("\nSummary statistics:")
print(X.describe().round(2))

# --------------------------------------------------------------------------
# STEP 2 — PROCESS: Train/test split ("Structural Integrity: The Split")
#   Split BEFORE scaling to avoid leaking test-set info into training stats.
# --------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y, shuffle=True
)

print("\n" + "=" * 60)
print("STEP 2: TRAIN / TEST SPLIT (80/20, stratified, shuffled)")
print("=" * 60)
print(f"Training samples: {X_train.shape[0]}  |  Testing samples: {X_test.shape[0]}")

# --------------------------------------------------------------------------
# STEP 3 — The Gatekeeper Rule: Feature Scaling
#   Fit scaler ONLY on training data, then transform both sets.
# --------------------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n" + "=" * 60)
print("STEP 3: FEATURE SCALING (StandardScaler: mean=0, variance=1)")
print("=" * 60)
print("Scaler fit on training data only, then applied to both train and test sets.")

# --------------------------------------------------------------------------
# STEP 4 — Tuning the Engine: choosing the optimal K (the "elbow")
#   IMPORTANT: K is tuned using cross-validation on the TRAINING set only.
# --------------------------------------------------------------------------
k_range = range(1, 21)
cv_error_rates = []
for k in k_range:
    knn_k = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn_k, X_train_scaled, y_train, cv=5, scoring="accuracy")
    cv_error_rates.append(1 - scores.mean())

best_k = k_range[int(np.argmin(cv_error_rates))]

plt.figure(figsize=(8, 5))
plt.plot(list(k_range), cv_error_rates, marker="o", color="#1b3a5c")
plt.scatter([best_k], [cv_error_rates[best_k - 1]], color="#e8622c", s=140,
            zorder=5, label=f"Optimal K = {best_k}")
plt.title("Tuning the Engine: Choosing K (5-Fold CV Error vs. K)")
plt.xlabel("K Value")
plt.ylabel("Cross-Validated Error Rate")
plt.xticks(list(k_range))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("k_tuning_curve.png", dpi=150)
plt.close()

print("\n" + "=" * 60)
print("STEP 4: CHOOSING K (5-fold cross-validation on training data)")
print("=" * 60)
print(f"Optimal K found: K = {best_k}")
print("(Note: K is selected via cross-validation on the training set only,")
print(" so the test set stays completely unseen until final evaluation.)")

# --------------------------------------------------------------------------
# STEP 5 — PROCESS: Instantiate, Fit, Predict (scikit-learn workflow)
# --------------------------------------------------------------------------
model = KNeighborsClassifier(n_neighbors=best_k)   # INSTANTIATE
model.fit(X_train_scaled, y_train)                  # FIT (memorize the map)
predictions = model.predict(X_test_scaled)           # PREDICT (apply logic)

# --------------------------------------------------------------------------
# STEP 6 — OUTPUT: Validation (Confusion Matrix, Accuracy, F1)
# --------------------------------------------------------------------------
acc = accuracy_score(y_test, predictions)
f1_macro = f1_score(y_test, predictions, average="macro")
f1_weighted = f1_score(y_test, predictions, average="weighted")
cm = confusion_matrix(y_test, predictions)
report = classification_report(y_test, predictions, target_names=class_names)

print("\n" + "=" * 60)
print(f"STEP 5-6: MODEL RESULTS (KNN, K={best_k})")
print("=" * 60)
print(f"Accuracy:          {acc:.4f}")
print(f"F1 Score (macro):  {f1_macro:.4f}")
print(f"F1 Score (weight): {f1_weighted:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nFull Classification Report:")
print(report)

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(6, 5.5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Confusion Matrix — KNN (K={best_k})\nAccuracy={acc:.2%}  F1(macro)={f1_macro:.2f}")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()

# Save a short results summary to a text file for the deliverable
with open("results_summary.txt", "w") as f:
    f.write("PROJECT 2: DATA CLASSIFICATION USING AI — RESULTS SUMMARY\n")
    f.write("=" * 60 + "\n")
    f.write(f"Dataset: Iris (150 samples, 4 features, 3 classes)\n")
    f.write(f"Algorithm: K-Nearest Neighbors (KNN)\n")
    f.write(f"Train/Test split: 80/20 (stratified)\n")
    f.write(f"Optimal K: {best_k}\n\n")
    f.write(f"Accuracy: {acc:.4f}\n")
    f.write(f"F1 Score (macro): {f1_macro:.4f}\n")
    f.write(f"F1 Score (weighted): {f1_weighted:.4f}\n\n")
    f.write("Confusion Matrix:\n")
    f.write(np.array2string(cm) + "\n\n")
    f.write("Classification Report:\n")
    f.write(report)

print("\nSaved: k_tuning_curve.png, confusion_matrix.png, results_summary.txt")