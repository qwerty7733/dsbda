# Assignment 6: Naive Bayes Classification on Iris Dataset
# DSBDAL - Group A

# Step 1: Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    classification_report
)

# Step 2 & 3: Load and Initialize the Iris Dataset
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['target'] = iris.target
df['species'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# Step 4: Data Preprocessing
print("\nNull Values:\n", df.isnull().sum())

# Separate features (X) and labels (y)
X = df[iris.feature_names]
y = df['target']

# Split into Train and Test sets (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTraining samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}")

# Step 5: Train Naive Bayes Model
gaussian = GaussianNB()
gaussian.fit(X_train, y_train)

# Step 6: Predict
y_pred = gaussian.predict(X_test)

# Step 7 & 8: Evaluate Performance
cm = confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)
error_rate = 1 - accuracy
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')

print("\n======= Confusion Matrix =======")
print(cm)

print("\n======= Performance Metrics =======")
print(f"Accuracy    : {accuracy * 100:.2f}%")
print(f"Error Rate  : {error_rate * 100:.2f}%")
print(f"Precision   : {precision * 100:.2f}%")
print(f"Recall      : {recall * 100:.2f}%")

# TP, FP, TN, FN per class from confusion matrix
print("\n======= TP, FP, TN, FN per Class =======")
for i, cls in enumerate(['setosa', 'versicolor', 'virginica']):
    TP = cm[i, i]
    FP = cm[:, i].sum() - TP
    FN = cm[i, :].sum() - TP
    TN = cm.sum() - TP - FP - FN
    print(f"{cls}: TP={TP}, FP={FP}, TN={TN}, FN={FN}")

print("\n======= Detailed Classification Report =======")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Visualize Confusion Matrix
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)
plt.title('Confusion Matrix - Naive Bayes (Iris Dataset)')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()
print("Confusion matrix plot saved.")