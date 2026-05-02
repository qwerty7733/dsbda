import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ─────────────────────────────────────────
# 1. Load Dataset
# ─────────────────────────────────────────
iris = load_iris(as_frame=True)
df = iris.frame
df.columns = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm', 'Species']
df['Species'] = df['Species'].map({0: 'Iris-setosa', 1: 'Iris-versicolor', 2: 'Iris-virginica'})

print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# ─────────────────────────────────────────
# 2. Features and Their Types
# ─────────────────────────────────────────
print("\n--- Feature Types ---")
print(df.dtypes)
print("\nNumeric features: SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm")
print("Nominal feature : Species")

# ─────────────────────────────────────────
# 3. Statistical Summary
# ─────────────────────────────────────────
print("\n--- Statistical Description ---")
print(df.describe())

# ─────────────────────────────────────────
# 4. Histograms for Each Feature
# ─────────────────────────────────────────
features = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('Histograms of Iris Features', fontsize=16)

for i, feature in enumerate(features):
    ax = axes[i // 2][i % 2]
    sns.histplot(data=df, x=feature, hue='Species', kde=True, ax=ax, bins=15)
    ax.set_title(f'Distribution of {feature}')
    ax.set_xlabel(feature)
    ax.set_ylabel('Frequency')

plt.tight_layout()
plt.savefig('iris_histograms.png')
plt.show()
print("Histogram saved as iris_histograms.png")

# ─────────────────────────────────────────
# 5. Box Plots for Each Feature
# ─────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('Box Plots of Iris Features', fontsize=16)

for i, feature in enumerate(features):
    ax = axes[i // 2][i % 2]
    sns.boxplot(data=df, x='Species', y=feature, ax=ax, palette='Set2')
    ax.set_title(f'Box Plot: {feature}')
    ax.set_xlabel('Species')
    ax.set_ylabel(feature)

plt.tight_layout()
plt.savefig('iris_boxplots.png')
plt.show()
print("Box plot saved as iris_boxplots.png")

# ─────────────────────────────────────────
# 6. Identify Outliers Using IQR Method
# ─────────────────────────────────────────
print("\n--- Outlier Detection (IQR Method) ---")
for feature in features:
    Q1 = df[feature].quantile(0.25)
    Q3 = df[feature].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[feature] < lower) | (df[feature] > upper)]
    print(f"{feature}: {len(outliers)} outlier(s) | Range: [{lower:.2f}, {upper:.2f}]")

# ─────────────────────────────────────────
# 7. Pairplot (Bonus - Distribution Comparison)
# ─────────────────────────────────────────
sns.pairplot(df, hue='Species', palette='husl')
plt.suptitle('Pairplot of Iris Dataset', y=1.02)
plt.savefig('iris_pairplot.png')
plt.show()
print("Pairplot saved as iris_pairplot.png")