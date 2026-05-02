import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the inbuilt Titanic dataset
dataset = sns.load_dataset('titanic')

# Basic dataset overview
print(dataset.shape)
print(dataset.head())

# ─────────────────────────────────────────
# A. DISTRIBUTION PLOTS
# ─────────────────────────────────────────

# 1. Dist Plot (age)
plt.figure()
sns.histplot(dataset['age'], bins=10, kde=True)
plt.title("Dist Plot - Age")
plt.show()

# Without KDE
plt.figure()
sns.histplot(dataset['age'], bins=10, kde=False)
plt.title("Dist Plot - Age (No KDE)")
plt.show()

# 2. Joint Plot - Scatter
sns.jointplot(x=dataset['age'], y=dataset['fare'], kind='scatter')
plt.suptitle("Joint Plot - Scatter", y=1.02)
plt.show()

# Joint Plot - Hex
sns.jointplot(x=dataset['age'], y=dataset['fare'], kind='hex')
plt.suptitle("Joint Plot - Hex", y=1.02)
plt.show()

# 3. Rug Plot
plt.figure()
sns.rugplot(dataset['fare'])
plt.title("Rug Plot - Fare")
plt.show()

# ─────────────────────────────────────────
# B. CATEGORICAL PLOTS
# ─────────────────────────────────────────

# 4. Bar Plot - Mean age by gender
plt.figure()
sns.barplot(x='sex', y='age', data=dataset)
plt.title("Bar Plot - Mean Age by Gender")
plt.show()

# Bar Plot - Std deviation of age by gender
plt.figure()
sns.barplot(x='sex', y='age', data=dataset, estimator=np.std)
plt.title("Bar Plot - Std Dev of Age by Gender")
plt.show()

# 5. Count Plot - Count of male/female passengers
plt.figure()
sns.countplot(x='sex', data=dataset)
plt.title("Count Plot - Passenger Gender")
plt.show()

# 6. Box Plot - Age by gender
plt.figure()
sns.boxplot(x='sex', y='age', data=dataset)
plt.title("Box Plot - Age by Gender")
plt.show()

# Box Plot with hue (survived)
plt.figure()
sns.boxplot(x='sex', y='age', data=dataset, hue='survived')
plt.title("Box Plot - Age by Gender & Survival")
plt.show()

# 7. Violin Plot - Age by gender
plt.figure()
sns.violinplot(x='sex', y='age', data=dataset)
plt.title("Violin Plot - Age by Gender")
plt.show()

# Violin Plot with hue (survived)
plt.figure()
sns.violinplot(x='sex', y='age', data=dataset, hue='survived')
plt.title("Violin Plot - Age by Gender & Survival")
plt.show()

# ─────────────────────────────────────────
# C. ADVANCED PLOTS
# ─────────────────────────────────────────

# 8. Strip Plot (no jitter)
plt.figure()
sns.stripplot(x='sex', y='age', data=dataset, jitter=False)
plt.title("Strip Plot - No Jitter")
plt.show()

# Strip Plot (with jitter)
plt.figure()
sns.stripplot(x='sex', y='age', data=dataset, jitter=True)
plt.title("Strip Plot - With Jitter")
plt.show()

# Strip Plot with hue
plt.figure()
sns.stripplot(x='sex', y='age', data=dataset, jitter=True, hue='survived')
plt.title("Strip Plot - Age by Gender & Survival")
plt.show()

# 9. Swarm Plot
plt.figure()
sns.swarmplot(x='sex', y='age', data=dataset)
plt.title("Swarm Plot - Age by Gender")
plt.show()

# Swarm Plot with hue
plt.figure()
sns.swarmplot(x='sex', y='age', data=dataset, hue='survived')
plt.title("Swarm Plot - Age by Gender & Survival")
plt.show()

# ─────────────────────────────────────────
# D. MATRIX PLOTS
# ─────────────────────────────────────────

# 10. Heatmap
corr = dataset.corr(numeric_only=True)

plt.figure()
sns.heatmap(corr)
plt.title("Heatmap - Correlation")
plt.show()

# Heatmap with annotations
plt.figure()
sns.heatmap(corr, annot=True)
plt.title("Heatmap - Correlation (Annotated)")
plt.show()

# ─────────────────────────────────────────
# ASSIGNMENT QUESTION 2
# Histogram of Fare distribution
# ─────────────────────────────────────────

plt.figure()
sns.histplot(dataset['fare'], kde=False, bins=10)
plt.title("Histogram - Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Count")
plt.show()