# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, classification_report
)

# Step 2 & 3: Load and Explore the Dataset
df = pd.read_csv('Social_Network_Ads.csv')
print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())

# Step 4: Data Preprocessing

# Drop unnecessary columns (User ID, Gender - non-numeric)
df = df.drop(['User ID', 'Gender'], axis=1)

# Independent (X) and Dependent (Y) variables
X = df[['Age', 'EstimatedSalary']]
y = df['Purchased']

# Train-Test Split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Feature Scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Step 5: Train the Logistic Regression Model
logreg = LogisticRegression(random_state=42)
logreg.fit(X_train, y_train)

# Step 6: Predict
y_pred = logreg.predict(X_test)

# Step 7 & 8: Evaluate the Model — Confusion Matrix & Metrics

cm = confusion_matrix(y_test, y_pred)

# Extract TP, TN, FP, FN
TN, FP, FN, TP = cm.ravel()

print("Confusion Matrix:")
print(cm)
print(f"\nTP (True Positive)  : {TP}")
print(f"TN (True Negative)  : {TN}")
print(f"FP (False Positive) : {FP}")
print(f"FN (False Negative) : {FN}")

# Metrics
accuracy   = accuracy_score(y_test, y_pred)
error_rate = 1 - accuracy
precision  = precision_score(y_test, y_pred)
recall     = recall_score(y_test, y_pred)

print(f"\nAccuracy   : {accuracy:.4f}")
print(f"Error Rate : {error_rate:.4f}")
print(f"Precision  : {precision:.4f}")
print(f"Recall     : {recall:.4f}")

# Detailed Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Optional: Visualize the Confusion Matrix
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Purchased', 'Purchased'],
            yticklabels=['Not Purchased', 'Purchased'])
plt.title('Confusion Matrix - Logistic Regression')
plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')
plt.tight_layout()
plt.show()



