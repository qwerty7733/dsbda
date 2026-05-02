import pandas as pd
import numpy as np

# Load dataset - using a sample HR-like dataset
# You can replace this with your own CSV: df = pd.read_csv('HR_Dataset.csv')
data = {
    'Age': [25, 32, 47, 55, 22, 38, 45, 29, 60, 34],
    'MonthlyIncome': [3000, 6000, 9000, 12000, 2500, 7500, 11000, 4000, 15000, 6500],
    'Attrition': ['Yes', 'No', 'No', 'No', 'Yes', 'No', 'No', 'Yes', 'No', 'No'],
    'BusinessTravel': ['Travel_Rarely', 'Travel_Frequently', 'Travel_Rarely',
                       'Travel_Rarely', 'Travel_Frequently', 'Travel_Rarely',
                       'Travel_Rarely', 'Travel_Frequently', 'Travel_Rarely', 'Travel_Rarely'],
    'AgeGroup': ['Young', 'Mid', 'Senior', 'Senior', 'Young', 'Mid', 'Senior', 'Young', 'Senior', 'Mid']
}

df = pd.DataFrame(data)
print("=== Dataset Head ===")
print(df.head())

# --- Mean, Median, Mode ---
print("\n=== Mean ===")
print("Mean of MonthlyIncome:", df.loc[:, "MonthlyIncome"].mean())
print("Mean of Age          :", df.loc[:, "Age"].mean())

print("\n=== Median ===")
print("Median of MonthlyIncome:", df.loc[:, "MonthlyIncome"].median())
print("Median of Age          :", df.loc[:, "Age"].median())

print("\n=== Mode ===")
print("Mode of MonthlyIncome:", df.loc[:, "MonthlyIncome"].mode()[0])
print("Mode of Age          :", df.loc[:, "Age"].mode()[0])

print("\n=== Standard Deviation ===")
print("Std Dev of MonthlyIncome:", df.loc[:, "MonthlyIncome"].std())
print("Std Dev of Age          :", df.loc[:, "Age"].std())

# --- Min & Max using numpy arrays ---
array1 = np.array(df['MonthlyIncome'])
array2 = np.array(df['Age'])

print("\n=== Min & Max ===")
print("Maximum MonthlyIncome:", max(array1))
print("Minimum MonthlyIncome:", min(array1))
print("Maximum Age          :", max(array2))
print("Minimum Age          :", min(array2))

# --- Summary statistics grouped by AgeGroup (categorical variable) ---
print("\n=== MonthlyIncome Grouped by AgeGroup ===")
grouped = df.groupby('AgeGroup')['MonthlyIncome'].agg(
    Mean='mean',
    Median='median',
    Std_Dev='std',
    Min='min',
    Max='max'
)
print(grouped)

# --- Create list of numeric values for each categorical response ---
income_by_group = df.groupby('AgeGroup')['MonthlyIncome'].apply(list)
print("\n=== Income List by AgeGroup ===")
for group, values in income_by_group.items():
    print(f"{group}: {values}")

# --- Replace categorical values with numeric ---
print("\n=== Encoding Categorical Columns ===")
df["BusinessTravel"].replace({"Travel_Rarely": 1, "Travel_Frequently": 0}, inplace=True)
df["Attrition"].replace({"Yes": 1, "No": 0}, inplace=True)
print(df.head())