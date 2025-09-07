import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import copy
import math
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Use MSE as cost function
def compute_cost(X, y, w, b): 
    m = X.shape[0] 

    f_wb = np.dot(X, w) + b
    cost = np.sum(np.power(f_wb - y, 2))

    total_cost = 1 / (2 * m) * cost

    return total_cost

# Compute gradient
def compute_gradient(X, y, w, b):
    m, n = X.shape

    err = (np.dot(X, w) + b) - y
    dj_dw = np.dot(X.T, err)    # dimension: (n,m)*(m,1)=(n,1)
    dj_db = np.sum(err)

    dj_dw = dj_dw / m # average over m samples
    dj_db = dj_db / m # average over m samples

    return dj_db, dj_dw

# Gradient descent
def gradient_descent(X, y, w_in, b_in, cost_function, gradient_function, alpha, num_iters):
    J_history = []
    w = copy.deepcopy(w_in)
    b = b_in

    for i in range(num_iters):
        dj_db, dj_dw = gradient_function(X, y, w, b)

        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        cost = cost_function(X, y, w, b)
        J_history.append(cost)

        if i % math.ceil(num_iters/10) == 0:
            print(f"Iteration {i:4d}: Cost {J_history[-1]:8.2f}")

    return w, b, J_history

# Prediction function
def predict(X, w, b):
    return np.dot(X, w) + b

# Mean Squared Error
def compute_mse(y1, y2):
    return np.mean((y1 - y2) ** 2)

# Plot cost 
def plot_cost(data, cost_type):
    plt.figure(figsize=(4, 2))
    plt.plot(data)
    plt.xlabel("Iteration Step")
    plt.ylabel(cost_type)
    plt.title("Cost vs. Iteration")
    plt.show()

# Plot predicted vs actual values
def plot_pred_actual(y_actual, y_pred):
    x_ul = int(math.ceil(max(y_actual.max(), y_pred.max()) / 10.0)) * 10
    y_ul = x_ul
    plt.figure(figsize=(4, 4))
    plt.scatter(y_actual, y_pred)
    plt.xlim(0, x_ul)
    plt.ylim(0, y_ul)
    plt.xlabel("Actual values")
    plt.ylabel("Predicted values")
    plt.title("Predicted vs Actual values")
    plt.show()

# Load data
data = pd.read_excel("Boston_Housing.xlsx")

# Split up predictors and target
y = data['MEDV']
X = data.drop(columns=['MEDV'])


# Distribution of predictors and relationship with target
# for col in X.columns:
#     fig, ax = plt.subplots(1, 2, figsize=(6,2))
#     ax[0].hist(X[col])
#     ax[1].scatter(X[col], y)
#     fig.suptitle(col)
#     plt.show()

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
standard_scaler = StandardScaler()
X_train_norm = standard_scaler.fit_transform(X_train)
X_test_norm  = standard_scaler.transform(X_test)

# Initialize parameters
w_init = np.zeros(X_train_norm.shape[1])
b_init = 0.0

# Gradient descent settings
iterations = 1000
alpha = 1e-2

w_out, b_out, J_hist = gradient_descent(X_train_norm, y_train, w_init, b_init, compute_cost, compute_gradient, alpha, iterations)
print(f"Training result: w = {w_out}, b = {b_out}")
print(f"Training MSE = {J_hist[-1]}")
plot_cost(J_hist, "MSE")

# Test the model
y_pred = predict(X_test_norm, w_out, b_out)
mse = compute_mse(y_test, y_pred)
print(f"Test MSE = {mse}")
plot_pred_actual(y_test, y_pred)


# --- Ridge regression ---
def compute_cost_ridge(X, y, w, b, lambda_=1):
    m = X.shape[0]

    f_wb = np.dot(X, w) + b
    cost = np.sum((f_wb - y) ** 2)

    reg_cost = np.sum(w ** 2)

    total_cost = (1/(2*m)) * cost + (lambda_/(2*m)) * reg_cost

    return total_cost

def compute_gradient_ridge(X, y, w, b, lambda_):
    m = X.shape[0]

    err = np.dot(X, w) + b - y
    dj_dw = np.dot(X.T, err) / m + (lambda_ / m) * w
    dj_db = np.sum(err) / m

    return dj_db, dj_dw

def gradient_descent_ridge(X, y, w_in, b_in, cost_function, gradient_function, alpha, lambda_, num_iters):
    J_history = []
    w = copy.deepcopy(w_in)
    b = b_in
    for i in range(num_iters):
        dj_db, dj_dw = gradient_function(X, y, w, b, lambda_)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
        cost = cost_function(X, y, w, b, lambda_)
        J_history.append(cost)
        if i % math.ceil(num_iters / 10) == 0:
            print(f"Iteration {i:4d} : Cost {J_history[-1]:8.2f}")
    return w, b, J_history

lambda_ = 1
w_ridge, b_ridge, J_hist_ridge = gradient_descent_ridge(X_train_norm, y_train, w_init, b_init, compute_cost_ridge, compute_gradient_ridge, alpha, lambda_, iterations)
print(f"Ridge Training result: w = {w_ridge}, b = {b_ridge}")
print(f"Ridge Training MSE = {J_hist_ridge[-1]}")
plot_cost(J_hist_ridge, "Ridge MSE")

# Test the model
y_pred = predict(X_test_norm, w_ridge, b_ridge)
mse = compute_mse(y_test, y_pred)
print(f"Ridge Test MSE = {mse}")
plot_pred_actual(y_test, y_pred)

# --- Lasso regression ---
def soft_threshold(rho, lamda_):
    if rho < - lamda_:
        return (rho + lamda_)
    elif rho >  lamda_:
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

iterations = 1000
lambda_ = 1e-4
tolerance = 1e-4

w_lasso, b_lasso, J_hist_lasso = coordinate_descent_lasso(X_train_norm, y_train, w_init, b_init, compute_cost_lasso, lambda_, iterations, tolerance)
print(f"Lasso Training result: w = {w_lasso}, b = {b_lasso}")
print(f"Lasso Training MSE = {J_hist_lasso[-1]}")
plot_cost(J_hist_lasso, "Lasso MSE")

# Test the model
y_pred = predict(X_test_norm, w_lasso, b_lasso)
mse = compute_mse(y_test, y_pred)
print(f"Lasso Test MSE = {mse}")
plot_pred_actual(y_test, y_pred)