"""
Assignment 3: MLflow Model Registry

This script trains a Lasso regression model on the Boston Housing dataset
and uses MLflow API to:
1. Log training parameters, metrics, and model artifacts
2. Register the trained model to MLflow Model Registry (a3 specific registry)
3. Transition the model to the "Staging" stage

Based on:
- a2/train_and_register.py: MLflow registration and model logging
- a0.py: Cost function, gradient descent foundation
- train_lasso.py: Lasso coordinate descent implementation

MLflow features used:
- mlflow.start_run(): Create a new run
- mlflow.log_param(): Log hyperparameters
- mlflow.log_metric(): Log performance metrics
- mlflow.pyfunc.log_model(): Log custom Python model
- mlflow.register_model(): Register model to registry
- MlflowClient: Manage model stages
"""

import pandas as pd
import numpy as np
import copy
import math
import mlflow
import mlflow.pyfunc
from mlflow.models import infer_signature
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import os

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

# Custom model wrapper for MLflow
class LassoModel(mlflow.pyfunc.PythonModel):
    def __init__(self, weights, bias, scaler, feature_names):
        self.weights = weights
        self.bias = bias
        self.scaler = scaler
        self.feature_names = feature_names
    
    def predict(self, context, model_input):
        # Normalize the input
        X_norm = self.scaler.transform(model_input)
        # Make predictions
        predictions = np.dot(X_norm, self.weights) + self.bias
        return predictions

def main():
    # Set MLflow tracking URI to use a3-specific mlruns directory
    mlflow_dir = os.path.join(os.path.dirname(__file__), "mlruns")
    mlflow.set_tracking_uri(f"file:///{mlflow_dir.replace(chr(92), '/')}")
    
    # Set experiment name (same as a2)
    mlflow.set_experiment("boston_housing_lasso")
    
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

    # Start MLflow run
    with mlflow.start_run(run_name="lasso_regression_training") as run:
        print("Training Lasso Regression Model for A3...")
        
        # Log parameters
        mlflow.log_param("iterations", iterations)
        mlflow.log_param("lambda", lambda_)
        mlflow.log_param("tolerance", tolerance)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)
        
        # Train the model
        w_lasso, b_lasso, J_hist_lasso = coordinate_descent_lasso(
            X_train_norm, y_train, w_init, b_init, 
            compute_cost_lasso, lambda_, iterations, tolerance
        )

        print(f"\nLasso Training result: w = {w_lasso}, b = {b_lasso}")
        
        # Make predictions
        y_train_pred = np.dot(X_train_norm, w_lasso) + b_lasso
        y_test_pred = np.dot(X_test_norm, w_lasso) + b_lasso
        
        # Calculate metrics
        train_mse = mean_squared_error(y_train, y_train_pred)
        test_mse = mean_squared_error(y_test, y_test_pred)
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        
        print(f"\nTraining Metrics:")
        print(f"  MSE: {train_mse:.4f}")
        print(f"  R2 Score: {train_r2:.4f}")
        print(f"\nTest Metrics:")
        print(f"  MSE: {test_mse:.4f}")
        print(f"  R2 Score: {test_r2:.4f}")
        
        # Log metrics
        mlflow.log_metric("train_mse", train_mse)
        mlflow.log_metric("test_mse", test_mse)
        mlflow.log_metric("train_r2", train_r2)
        mlflow.log_metric("test_r2", test_r2)
        mlflow.log_metric("final_cost", J_hist_lasso[-1])
        
        # Log weights as parameters or artifacts
        for i, (feature, weight) in enumerate(zip(X.columns, w_lasso)):
            mlflow.log_param(f"weight_{feature}", weight)
        mlflow.log_param("bias", b_lasso)
        
        # Create custom model instance
        lasso_model = LassoModel(
            weights=w_lasso,
            bias=b_lasso,
            scaler=standard_scaler,
            feature_names=list(X.columns)
        )
        
        # Infer model signature
        signature = infer_signature(X_train, y_train_pred)
        
        # Log the model with MLflow
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=lasso_model,
            signature=signature,
            input_example=X_train.iloc[:5]
        )
        
        print(f"\nModel logged in run: {run.info.run_id}")
        
        # Register the model to MLflow Model Registry (a3 specific registry)
        model_uri = f"runs:/{run.info.run_id}/model"
        model_name = "boston_housing_lasso_model"
        
        print(f"\nRegistering model '{model_name}' to MLflow Model Registry (A3)...")
        model_version = mlflow.register_model(
            model_uri=model_uri,
            name=model_name
        )
        
        print(f"\nModel registered successfully!")
        print(f"  Model Name: {model_name}")
        print(f"  Version: {model_version.version}")
        print(f"  Run ID: {run.info.run_id}")
        
        # Optionally, transition the model to a specific stage
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        
        # Transition to "Staging" stage
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage="Staging"
        )
        print(f"\nModel version {model_version.version} transitioned to 'Staging' stage")

if __name__ == "__main__":
    main()
