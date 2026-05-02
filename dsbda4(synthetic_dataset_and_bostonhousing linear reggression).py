import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

# Step 1: Data
x = np.array([95, 85, 80, 70, 60])
y = np.array([85, 95, 70, 65, 70])

# Step 2: Fit Linear Regression using polyfit
model = np.polyfit(x, y, 1)
print("Model coefficients (slope, intercept):", model)

# Step 3: Predict
predict = np.poly1d(model)
y_pred = predict(x)
print("Predicted values:", y_pred)

# Step 4: Predict for x=65
print("Predicted score for x=65:", predict(65))

# Step 5: R² Score
print("R² Score:", r2_score(y, y_pred))

# Step 6: Plot
y_line = model[1] + model[0] * x
plt.plot(x, y_line, c='r', label='Regression Line')
plt.scatter(x, y_pred, label='Predicted', color='blue')
plt.scatter(x, y, c='red', label='Actual')
plt.xlabel("Score in X Standard")
plt.ylabel("Score in XII Standard")
plt.title("Linear Regression - Student Scores")
plt.legend()
plt.show()

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------------------------
# Step 1: Load Boston Dataset (sklearn-safe method)
# -----------------------------------------------
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep=r"\s+", skiprows=22, header=None)
data_vals = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]

feature_names = ['CRIM','ZN','INDUS','CHAS','NOX','RM','AGE',
                 'DIS','RAD','TAX','PTRATIO','B','LSTAT']

data = pd.DataFrame(data_vals, columns=feature_names)

# Step 2: Add target (PRICE)
data['PRICE'] = target

# Step 3: Preview
print(data.head())
print("Shape:", data.shape)

# Step 4: Check for missing values
print("\nMissing values:\n", data.isnull().sum())

# Step 5: Split features and target
X = data.drop(['PRICE'], axis=1)
y = data['PRICE']

# Step 6: Train-Test Split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

# Step 7: Train Linear Regression Model
lm = LinearRegression()
lm.fit(X_train, y_train)

# Step 8: Predictions
y_train_pred = lm.predict(X_train)
y_test_pred  = lm.predict(X_test)

# Step 9: Performance Metrics
mse_train = mean_squared_error(y_train, y_train_pred)
mse_test  = mean_squared_error(y_test, y_test_pred)
rmse_train = np.sqrt(mse_train)
rmse_test  = np.sqrt(mse_test)
r2_train  = r2_score(y_train, y_train_pred)
r2_test   = r2_score(y_test, y_test_pred)

print(f"\nTraining MSE  : {mse_train:.4f}")
print(f"Testing  MSE  : {mse_test:.4f}")
print(f"Training RMSE : {rmse_train:.4f}")
print(f"Testing  RMSE : {rmse_test:.4f}")
print(f"Training R²   : {r2_train:.4f}")
print(f"Testing  R²   : {r2_test:.4f}")

# Step 10: Plot — Actual vs Predicted
plt.figure(figsize=(8, 5))
plt.scatter(y_train, y_train_pred, c='blue', marker='o', label='Training Data', alpha=0.6)
plt.scatter(y_test,  y_test_pred,  c='lightgreen', marker='s', label='Test Data', alpha=0.6)
plt.xlabel('True Values')
plt.ylabel('Predicted Values')
plt.title('True Value vs Predicted Value — Boston Housing')
plt.legend(loc='upper left')
plt.tight_layout()
plt.show()