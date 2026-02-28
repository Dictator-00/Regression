import pandas as pd
import numpy as np

df = pd.read_csv("train.csv")


df["datetime"] = pd.to_datetime(df["datetime"])
df["month"] = df["datetime"].dt.month
df["hour"] = df["datetime"].dt.hour

# Drop columns we should not use as features
df = df.drop(columns=["datetime", "casual", "registered"])

#Shuffle and 80-20 split
df = df.sample(frac=1.0, random_state=52).reset_index(drop=True)

n = len(df)
train_size = int(0.8 * n)

train = df.iloc[:train_size]
test = df.iloc[train_size:]

# Make X and y
y_train = train["count"].to_numpy(dtype=float)
X_train = train.drop(columns=["count"]).to_numpy(dtype=float)

y_test = test["count"].to_numpy(dtype=float)
X_test = test.drop(columns=["count"]).to_numpy(dtype=float)

#Add intercept term
X_train_aug = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
X_test_aug = np.hstack([np.ones((X_test.shape[0], 1)), X_test])

#Train using normal equation
beta = np.linalg.pinv(X_train_aug.T @ X_train_aug) @ (X_train_aug.T @ y_train)

#Predicting on test
y_pred = X_test_aug @ beta

#Metrics: MSE and R2
mse = np.mean((y_pred - y_test) ** 2)
ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
ss_res = np.sum((y_test - y_pred) ** 2)
r2 = 1 - ss_res / ss_total

print("Coefficients (intercept first):")
print(beta)
print("MSE :", mse)
print("R2 :", r2)
