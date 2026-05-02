# ============================================================
# DS & BDAL Assignment 1 - Data Preprocessing & Normalization
# Dataset: Iris Dataset (UCI Machine Learning Repository)
# ============================================================

# STEP 1: Import all required libraries
import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.datasets import load_iris

print("=" * 50)
print("STEP 1: Libraries Imported Successfully")
print("=" * 50)

# ============================================================
# STEP 2: Load Dataset from UCI Repository
# Source: https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data
# ============================================================

csv_url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
col_names = ['Sepal_Length', 'Sepal_Width', 'Petal_Length', 'Petal_Width', 'Species']

df = pd.read_csv(csv_url, names=col_names)

print("\nDataset loaded from: https://archive.ics.uci.edu/ml/machine-learning-databases/iris/")
print("Description: The Iris dataset contains 150 samples from 3 species of Iris flowers.")
print("Each sample has 4 features: Sepal Length, Sepal Width, Petal Length, Petal Width.\n")

# ============================================================
# STEP 3: Basic Exploration
# ============================================================

print("=" * 50)
print("STEP 3: Basic Dataset Exploration")
print("=" * 50)

print("\n-- First 5 rows (head) --")
print(df.head())

print("\n-- Last 5 rows (tail) --")
print(df.tail())

print("\n-- Shape (rows, columns) --")
print(df.shape)

print("\n-- Column Names --")
print(df.columns.tolist())

print("\n-- Index --")
print(df.index)

# ============================================================
# STEP 4: Data Preprocessing - Missing Values & Statistics
# ============================================================

print("\n" + "=" * 50)
print("STEP 4: Data Preprocessing")
print("=" * 50)

print("\n-- Check for Missing Values (isnull()) --")
print(df.isnull())

print("\n-- Any missing values per column? --")
print(df.isnull().any())

print("\n-- Count of missing values per column --")
print(df.isnull().sum())

print("\n-- Total missing values in entire DataFrame --")
print(df.isnull().sum().sum())

print("\n-- Row-wise missing value count --")
print(df.isnull().sum(axis=1))

print("\n-- Statistical Description (describe()) --")
print(df.describe())

print("\n-- Data Types of each column --")
print(df.dtypes)

print("\n-- Variable Description --")
print("""
Sepal_Length  : float64 - Length of the sepal in cm (Numeric)
Sepal_Width   : float64 - Width of the sepal in cm  (Numeric)
Petal_Length  : float64 - Length of the petal in cm (Numeric)
Petal_Width   : float64 - Width of the petal in cm  (Numeric)
Species       : object  - Type of Iris flower        (Categorical)
""")

# ============================================================
# STEP 5: Data Formatting and Type Conversion
# ============================================================

print("=" * 50)
print("STEP 5: Data Formatting & Type Conversion")
print("=" * 50)

print("\n-- Data types before conversion --")
print(df.dtypes)

# Convert Petal_Length to int as an example of type conversion
df['Petal_Length'] = df['Petal_Length'].astype("int")

print("\n-- Data types after converting Petal_Length to int --")
print(df.dtypes)

print("\n-- First 5 rows after type conversion --")
print(df.head())

# ============================================================
# STEP 6: Data Normalization (Min-Max Scaling)
# ============================================================

print("\n" + "=" * 50)
print("STEP 6: Data Normalization (Min-Max Scaling)")
print("=" * 50)

# Select only numeric columns for normalization
numeric_cols = ['Sepal_Length', 'Sepal_Width', 'Petal_Length', 'Petal_Width']
x = df[numeric_cols].values.astype(float)

# Create MinMaxScaler object
min_max_scaler = preprocessing.MinMaxScaler()

# Fit and transform
x_scaled = min_max_scaler.fit_transform(x)

# Create normalized DataFrame
df_normalized = pd.DataFrame(x_scaled, columns=numeric_cols)

print("\n-- Normalized DataFrame (Min-Max Scaled, range 0 to 1) --")
print(df_normalized.head(10))

# ============================================================
# STEP 7: Turn Categorical Variables into Quantitative (Label Encoding)
# ============================================================

print("\n" + "=" * 50)
print("STEP 7: Label Encoding - Categorical to Quantitative")
print("=" * 50)

print("\n-- Unique values in Species before encoding --")
print(df['Species'].unique())

# Define Label Encoder
label_encoder = preprocessing.LabelEncoder()

# Encode the Species column
df['Species'] = label_encoder.fit_transform(df['Species'])

print("\n-- Unique values in Species after encoding --")
print(df['Species'].unique())
print("(0=Iris-setosa, 1=Iris-versicolor, 2=Iris-virginica)")

print("\n-- Final DataFrame after all operations --")
print(df.head(10))

print("\n-- Final Data Types --")
print(df.dtypes)

print("\n" + "=" * 50)
print("Practical Completed Successfully!")
print("=" * 50)