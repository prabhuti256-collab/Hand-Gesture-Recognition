
# Hand Gesture Recognition using Random Forest

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# ---------------- LOAD DATASET ----------------

DATASET_PATH = "dataset/gesture_data.csv"

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        "Gesture dataset not found. Run collect_data.py first."
    )

data = pd.read_csv(DATASET_PATH)

print("Dataset Loaded Successfully!")
print("Dataset Shape:", data.shape)

# ---------------- DATA CLEANING ----------------

data = data.dropna()

if "gesture" not in data.columns:
    raise ValueError("Gesture label column is missing.")

X = data.drop(columns=["gesture"])
y = data["gesture"]

# Convert features to numeric values
X = X.apply(pd.to_numeric, errors="coerce")

valid_rows = X.notna().all(axis=1)

X = X.loc[valid_rows]
y = y.loc[valid_rows]

if y.nunique() < 2:
    raise ValueError(
        "At least two different gesture classes are required."
    )

print("\nGesture Distribution:")
print(y.value_counts())

# ---------------- TRAIN TEST SPLIT ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# ---------------- TRAIN RANDOM FOREST ----------------

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# ---------------- PREDICTION ----------------

y_pred = model.predict(X_test)

# ---------------- MODEL EVALUATION ----------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\nMODEL PERFORMANCE")
print("-------------------------")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nClassification Report:")
report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print(report)

# ---------------- SAVE METRICS ----------------

metrics = {
    "Accuracy": float(accuracy),
    "Precision": float(precision),
    "Recall": float(recall),
    "F1 Score": float(f1),
    "Training Samples": int(len(X_train)),
    "Testing Samples": int(len(X_test)),
    "Total Samples": int(len(X)),
    "Classes": sorted(y.unique().tolist())
}

with open("model_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

with open("classification_report.txt", "w") as file:
    file.write(report)

# ---------------- CONFUSION MATRIX ----------------

labels = sorted(y.unique().tolist())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("Hand Gesture Confusion Matrix")
plt.xlabel("Predicted Gesture")
plt.ylabel("Actual Gesture")
plt.tight_layout()

plt.savefig("confusion_matrix.png")
plt.close()

# ---------------- CLASS DISTRIBUTION ----------------

plt.figure(figsize=(9, 5))

sns.countplot(
    data=data,
    x="gesture",
    order=labels
)

plt.title("Gesture Dataset Distribution")
plt.xlabel("Hand Gestures")
plt.ylabel("Number of Samples")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig("gesture_distribution.png")
plt.close()

# ---------------- SAVE MODEL ----------------

joblib.dump(model, "gesture_model.pkl")

print("\nHand Gesture Recognition Completed Successfully!")

print("\nFiles Saved:")
print("1. gesture_model.pkl")
print("2. model_metrics.json")
print("3. classification_report.txt")
print("4. confusion_matrix.png")
print("5. gesture_distribution.png")

