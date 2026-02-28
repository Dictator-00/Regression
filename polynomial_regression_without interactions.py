import pandas as pd
import numpy as np

#Load train and test files
train = pd.read_csv("train_preprocessed_rs52.csv")
test = pd.read_csv("test_preprocessed_rs52.csv")


y_train = train["count"].to_numpy(float)
y_test = test["count"].to_numpy(float)

#Feature columns (exclude count and datetime – we use month/hour instead)
features = [c for c in train.columns if c != "count"]

X_train_raw = train[features].to_numpy(float)
X_test_raw  = test[features].to_numpy(float)



def make_poly_features(X, degree):
    """
    Returns: [x, x^2, x^3, ..., x^degree]
    Does NOT create cross terms.
    """
    X_poly = X.copy()  # x
    for d in range(2, degree + 1):
        X_poly = np.hstack([X_poly, X**d])  # add x^d
    return X_poly



def train_and_eval(degree):

    #Create polynomial features
    X_train_poly = make_poly_features(X_train_raw, degree)
    X_test_poly  = make_poly_features(X_test_raw, degree)

    #Add constant term
    X_train_aug = np.hstack([np.ones((X_train_poly.shape[0], 1)), X_train_poly])
    X_test_aug  = np.hstack([np.ones((X_test_poly.shape[0], 1)), X_test_poly])

    #Normal Equation: beta = (X^T X)^(-1) X^T y
    beta = np.linalg.pinv(X_train_aug.T @ X_train_aug) @ (X_train_aug.T @ y_train)

    #Predictions
    y_pred = X_test_aug @ beta

    #Metrics
    mse = np.mean((y_pred - y_test)**2)
    ss_total = np.sum((y_test - np.mean(y_test))**2)
    ss_res = np.sum((y_test - y_pred)**2)
    r2 = 1 - ss_res / ss_total

    return mse, r2, beta



for d in [2, 3, 4]:
    mse, r2, beta = train_and_eval(d)
    print("Coefficients (intercept first) for degree",d," :")
    print(beta)
    print("MSE:", mse)
    print("R2 :", r2)
