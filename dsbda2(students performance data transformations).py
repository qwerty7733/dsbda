import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# STEP 0: Create the Sample Dataset
# ==========================================
# Creating a dataset mimicking "StudentsPerformance" with deliberate missing values and outliers
data = {
    'Math_Score': [65, 70, np.nan, 75, 180, 68, 72, 60, 77, 69], # 180 is an outlier, np.nan is missing
    'Reading_Score': [80, 85, 90, 88, 75, 20, 92, 95, np.nan, 84], # 20 is an outlier
    'Writing_Score': [65, 70, 75, 80, 68, 72, np.nan, 78, 60, 66],
    'Placement_Score': [85, 90, 95, 80, 75, 100, 88, np.nan, 92, 86],
    'Club_Join_Date': [2018, 2019, 2020, 2021, 2018, 2019, 2020, 2021, 2018, 2019],
    'Placement_Offer_Count': [1, 2, 3, 2, 1, 3, 2, 3, 2, 1]
}

df = pd.DataFrame(data)
print("--- Initial Dataset ---")
print(df)

# ==========================================
# STEP 1: Scan and Handle Missing Values
# ==========================================
print("\n--- Missing Values Before Handling ---")
print(df.isnull().sum())

# Filling missing values with the mean of their respective columns
for col in ['Math_Score', 'Reading_Score', 'Writing_Score', 'Placement_Score']:
    mean_val = df[col].mean()
    df[col].fillna(value=mean_val, inplace=True)

print("\n--- Missing Values After Handling ---")
print(df.isnull().sum())


# ==========================================
# STEP 2: Scan and Handle Outliers
# ==========================================
# Visualizing Outliers using Boxplot
plt.figure(figsize=(10, 5))
df.boxplot(column=['Math_Score', 'Reading_Score', 'Writing_Score', 'Placement_Score'])
plt.title("Boxplot Before Outlier Treatment")
plt.show()

# Handling Outliers using IQR (Inter-Quartile Range) for Math_Score
Q1 = df['Math_Score'].quantile(0.25)
Q3 = df['Math_Score'].quantile(0.75)
IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print(f"\nMath Score IQR Boundaries: Lower={lower_limit:.2f}, Upper={upper_limit:.2f}")

# Capping the outliers (Replacing values outside the IQR bounds with the boundary values)
df['Math_Score'] = np.where(df['Math_Score'] > upper_limit, upper_limit, 
                   np.where(df['Math_Score'] < lower_limit, lower_limit, df['Math_Score']))


# ==========================================
# STEP 3: Apply Data Transformations
# ==========================================
# Transformation 1: Attribute Construction (Changing the scale)
# Converting 'Club_Join_Date' into a 'Duration_in_Years' feature (assuming current year is 2024)
current_year = 2024
df['Club_Duration_Years'] = current_year - df['Club_Join_Date']

# Transformation 2: Normalization by Decimal Scaling / Decreasing Skewness
# Applying log10 transformation to decrease skewness in Placement_Score
df['Log_Placement_Score'] = np.log10(df['Placement_Score'])

print("\n--- Final Transformed Dataset ---")
print(df[['Math_Score', 'Club_Join_Date', 'Club_Duration_Years', 'Placement_Score', 'Log_Placement_Score']].head())