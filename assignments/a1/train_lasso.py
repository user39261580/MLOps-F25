import pandas as pd
import numpy as np
import copy
import math
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Soft threshold function for Lasso
def soft_threshold(rho, lamda_):
    if rho < - lamda_:
        return (rho + lamda_)
    elif rho > lamda_:
        return (rho - lamda_)
    else: 
        return 0
    
def compute_residuals(X, y, w, b):
    return y - (np.dot(X, w) + b)

def compute_rho_j(X, y, w, b, j):
    X_k = np.delete(X, j, axis=1)    # remove the jth element
    w_k = np.delete(w, j)    # remove the jth element

    err = compute_residuals(X_k, y, w_k, b)

    X_j = X[:,j]
    rho_j = np.dot(X_j, err)

    return rho_j

def compute_cost_lasso(X, y, w, b, lambda_):
    m = X.shape[0]
    f_wb = np.dot(X, w) + b
    cost = np.sum((f_wb - y) ** 2)
    reg_cost = np.sum(np.abs(w))
    total_cost = (1/(2*m)) * cost + (lambda_/m) * reg_cost
    return total_cost

def coordinate_descent_lasso(X, y, w_in, b_in, cost_function, lambda_, num_iters=1000, tolerance=1e-4):
    J_history = []
    w = copy.deepcopy(w_in)
    b = b_in
    n = X.shape[1]

    for i in range(num_iters):
        # Update weights
        for j in range(n):
            X_j = X[:,j]
            rho_j = compute_rho_j(X, y, w, b, j)
            w[j] = soft_threshold(rho_j, lambda_) / np.sum(X_j ** 2)

        # Update bias
        b = np.mean(y - np.dot(X, w))
        err = compute_residuals(X, y, w, b)

        # Calculate total cost
        cost = cost_function(X, y, w, b, lambda_)
        J_history.append(cost)

        if i % math.ceil(num_iters/10) == 0:
            print(f"Iteration {i:4d}: Cost {J_history[-1]:8.2f}")

        # Check convergence
        if np.max(np.abs(err)) < tolerance:
            break

    return w, b, J_history

# Load data
data = pd.read_excel("../a0/Boston_Housing.xlsx")

# Split up predictors and target
y = data['MEDV']
X = data.drop(columns=['MEDV'])

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
standard_scaler = StandardScaler()
X_train_norm = standard_scaler.fit_transform(X_train)
X_test_norm = standard_scaler.transform(X_test)

# Initialize parameters
w_init = np.zeros(X_train_norm.shape[1])
b_init = 0.0

# Lasso settings
iterations = 1000
lambda_ = 1e-4
tolerance = 1e-4

print("Training Lasso Regression Model...")
w_lasso, b_lasso, J_hist_lasso = coordinate_descent_lasso(
    X_train_norm, y_train, w_init, b_init, 
    compute_cost_lasso, lambda_, iterations, tolerance
)

print(f"\nLasso Training result: w = {w_lasso}, b = {b_lasso}")
print(f"Lasso Training MSE = {J_hist_lasso[-1]}")

# Save the model parameters
model_data = {
    'weights': w_lasso,
    'bias': b_lasso,
    'scaler': standard_scaler,
    'feature_names': list(X.columns)
}

with open('lasso_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("\nModel saved to lasso_model.pkl")
print(f"Feature names: {model_data['feature_names']}")
