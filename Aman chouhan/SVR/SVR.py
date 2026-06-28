# SVR - Laptop Price Prediction

# Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score


# Load Dataset

df = pd.read_csv("laptop_data.csv")


# Dataset Information

print("Shape :", df.shape)

print("\nColumns")
print(df.columns)

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows")
print(df.duplicated().sum())

print("\nDataset Information")
print(df.info())

print("\nStatistical Summary")
print(df.describe())


# Data Cleaning

if "Unnamed: 0" in df.columns:
    df.drop("Unnamed: 0", axis=1, inplace=True)

df.drop_duplicates(inplace=True)

if df["Ram"].dtype == "object":
    df["Ram"] = df["Ram"].str.replace("GB", "", regex=False).astype(int)

if df["Weight"].dtype == "object":
    df["Weight"] = df["Weight"].str.replace("kg", "", regex=False).astype(float)


# Encoding

le = LabelEncoder()

for col in df.columns:
    if df[col].dtype == "object":
        df[col] = le.fit_transform(df[col])


# Data Visualization

plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(df["Price"], bins=30, kde=True)
plt.title("Price Distribution")
plt.show()


# Feature Selection

X = df.drop("Price", axis=1)
y = df["Price"]


# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Feature Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Model Training

model = SVR(
    kernel="rbf",
    C=100,
    gamma="scale",
    epsilon=0.1
)

model.fit(X_train, y_train)


# Prediction

y_pred = model.predict(X_test)


# Model Evaluation

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("--------------------------")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE :", rmse)
print("R2 Score :", r2)


# Actual vs Predicted

plt.figure(figsize=(8,5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Price")

plt.show()


# Error Distribution

errors = y_test - y_pred

plt.figure(figsize=(8,5))

plt.hist(errors, bins=30)

plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Error Distribution")

plt.show()


# Sample Prediction

sample = X.iloc[[0]]

sample = scaler.transform(sample)

prediction = model.predict(sample)

print("\nPredicted Price :", prediction[0])
print("Actual Price :", y.iloc[0])


# User Prediction

company = int(input("Company Code: "))
typename = int(input("TypeName Code: "))
inches = float(input("Inches: "))
screen = int(input("ScreenResolution Code: "))
cpu = int(input("CPU Code: "))
ram = int(input("RAM (GB): "))
memory = int(input("Memory Code: "))
gpu = int(input("GPU Code: "))
opsys = int(input("Operating System Code: "))
weight = float(input("Weight (kg): "))

new_data = [[
    company,
    typename,
    inches,
    screen,
    cpu,
    ram,
    memory,
    gpu,
    opsys,
    weight
]]

new_data = scaler.transform(new_data)

predicted_price = model.predict(new_data)

print("\nPredicted Laptop Price :", predicted_price[0])