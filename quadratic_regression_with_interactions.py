import pandas as pd
import numpy as np

#Load train and test files
train = pd.read_csv("train_preprocessed_rs52.csv")
test = pd.read_csv("test_preprocessed_rs52.csv")


y_train = train["count"].to_numpy(float)
y_test = test["count"].to_numpy(float)

#Feature columns (exclude count and datetime – we use month/hour instead)
features = [c for c in train.columns if c not in ["count", "datetime"]]

X_train_raw = train[features].to_numpy(float)
X_test_raw  = test[features].to_numpy(float)


def make_quadratic_with_interactions(X):
    """
    - linear terms: x_i
    - squared terms: x_i^2
    - interaction terms: x_i * x_j  (for i < j)
    """
    n_samples, n_features = X.shape

    # Linear and squared terms
    X_lin = X                    # x_i
    X_sq  = X ** 2               # x_i^2

    # Interaction terms x_i * x_j  (i < j)
    inter_terms = []
    for i in range(n_features):
        for j in range(i + 1, n_features):
            inter_terms.append((X[:, i] * X[:, j]).reshape(-1, 1))

    if inter_terms:
        X_inter = np.hstack(inter_terms)
        X_quad = np.hstack([X_lin, X_sq, X_inter])
    else:
        # Just in case only 1 feature exists
        X_quad = np.hstack([X_lin, X_sq])

    return X_quad


#Build quadratic features for train and test
X_train_quad = make_quadratic_with_interactions(X_train_raw)
X_test_quad  = make_quadratic_with_interactions(X_test_raw)

#Add constant term
X_train_aug = np.hstack([np.ones((X_train_quad.shape[0], 1)), X_train_quad])
X_test_aug  = np.hstack([np.ones((X_test_quad.shape[0], 1)), X_test_quad])

#Train using Normal Equation
beta = np.linalg.pinv(X_train_aug.T @ X_train_aug) @ (X_train_aug.T @ y_train)

#Predict on test
y_pred = X_test_aug @ beta

# Metrics
mse = np.mean((y_pred - y_test)**2)
ss_total = np.sum((y_test - np.mean(y_test))**2)
ss_res = np.sum((y_test - y_pred)**2)
r2 = 1 - ss_res / ss_total


#print("Features used:", features)
#print("Number of original features:", len(features))
#print("Shape of quadratic design matrix (train):", X_train_aug.shape)
#print("\nQuadratic Polynomial Model (with degree-2 interactions):")
print("Coefficients (intercept first):")
print(beta)
print("MSE :", mse)
print("R2 :", r2)
