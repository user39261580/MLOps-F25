import pickle
import numpy as np
import os

# Load the trained model
model_path = os.path.join(os.path.dirname(__file__), 'lasso_model.pkl')

with open(model_path, 'rb') as f:
    model_data = pickle.load(f)

weights = model_data['weights']
bias = model_data['bias']
scaler = model_data['scaler']
feature_names = model_data['feature_names']

def predict_medv(input_features: dict) -> float:
    """
    Predict median value (MEDV) using the trained Lasso regression model.
    
    Args:
        input_features: Dictionary containing feature values with keys:
                       CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS, RAD, TAX, PTRATIO, B, LSTAT
    
    Returns:
        Predicted median value (MEDV)
    """
    # Extract features in the correct order
    feature_values = []
    for feature_name in feature_names:
        if feature_name not in input_features:
            raise ValueError(f"Missing feature: {feature_name}")
        feature_values.append(input_features[feature_name])
    
    # Convert to numpy array and reshape for single prediction
    X = np.array(feature_values).reshape(1, -1)
    
    # Normalize using the saved scaler
    X_norm = scaler.transform(X)
    
    # Make prediction
    prediction = np.dot(X_norm, weights) + bias
    
    return float(prediction[0])
