# ======================================
# IRIS FLOWER CLASSIFICATION PROJECT
# ======================================

# -------------------------------
# STEP 1 — Import Libraries
# -------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# -------------------------------
# STEP 2 — Load Dataset
# -------------------------------

df = pd.read_csv("data/iris.csv")

# Show columns
print("\nCOLUMNS:")
print(df.columns)

# Remove Id column if it exists
if "Id" in df.columns:
    df = df.drop("Id", axis=1)

# -------------------------------
# STEP 3 — Show Dataset
# -------------------------------

print("\nFIRST 5 ROWS")
print(df.head())

print("\nDATASET INFO")
print(df.info())

print("\nSTATISTICS")
print(df.describe())

# -------------------------------
# STEP 4 — Visualization
# -------------------------------

sns.pairplot(df, hue="Species")
plt.show()

# -------------------------------
# STEP 5 — Features and Labels
# -------------------------------

X = df.drop("Species", axis=1)
y = df["Species"]

# -------------------------------
# STEP 6 — Train Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# STEP 7 — Train Model
# -------------------------------

model = KNeighborsClassifier(n_neighbors=3)

model.fit(X_train, y_train)

# -------------------------------
# STEP 8 — Predictions
# -------------------------------

y_pred = model.predict(X_test)

# -------------------------------
# STEP 9 — Accuracy
# -------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY")
print(accuracy)

# -------------------------------
# STEP 10 — Classification Report
# -------------------------------

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))

# -------------------------------
# STEP 11 — Confusion Matrix
# -------------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.show()

# -------------------------------
# STEP 12 — Custom Prediction
# -------------------------------

sample = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(sample)

print("\nCUSTOM PREDICTION")
print("Predicted Species:", prediction[0])