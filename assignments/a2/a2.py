"""
Assignment 2: FastAPI App with MLflow Model Registry

This FastAPI application loads a trained Lasso regression model from MLflow Model Registry
instead of using a hard-coded pickle file.

Key differences from a1.py:
- Loads model from MLflow Registry using mlflow.pyfunc.load_model()
- Supports loading specific model versions or stages (e.g., "Production", "Staging")
- No need for pickle files - model is retrieved from MLflow tracking server
"""

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient
import pandas as pd
import os
from datetime import datetime
from typing import Optional

app = FastAPI(
    title="Assignment 2: API with MLflow Model Registry",
    description="This API allows you to predict Boston housing prices using a machine learning model registered in MLflow.",
    version="0.1.0"
)

# MLflow configuration
MODEL_NAME = "boston_housing_lasso_model"
DEFAULT_MODEL_VERSION = 1

# Initialize MLflow client
mlflow_client = MlflowClient()

def get_latest_model_version():
    """Get the latest version number of the registered model"""
    try:
        versions = mlflow_client.search_model_versions(f"name='{MODEL_NAME}'")
        if versions:
            # Sort by version number and get the latest
            latest = max(versions, key=lambda x: int(x.version))
            return int(latest.version)
        return DEFAULT_MODEL_VERSION
    except Exception as e:
        print(f"Error getting latest model version: {e}")
        return DEFAULT_MODEL_VERSION

def load_model_by_version(version: int = None):
    """Load a specific version of the model from MLflow Registry"""
    try:
        if version is None:
            version = get_latest_model_version()
        
        model_uri = f"models:/{MODEL_NAME}/{version}"
        print(f"Loading model from MLflow Registry: {model_uri}")
        loaded_model = mlflow.pyfunc.load_model(model_uri)
        print(f"Model loaded successfully from {model_uri}")
        return loaded_model, version
    except Exception as e:
        print(f"Error loading model version {version}: {e}")
        return None, None

# Load default model on startup
model, current_model_version = load_model_by_version(DEFAULT_MODEL_VERSION)

class InputParams(BaseModel):
    CRIM: float
    ZN: float
    INDUS: float
    CHAS: int  # CHAS is a binary indicator (0 or 1), should be int
    NOX: float
    RM: float
    AGE: float
    DIS: float
    RAD: int  # RAD is an index, should be int
    TAX: int
    PTRATIO: float
    B: float
    LSTAT: float

@app.get("/")
def root():
    """Root endpoint with API information"""
    return {
        "message": "Boston Housing Price Prediction API",
        "app_version": app.version,
        "model_name": MODEL_NAME,
        "default_model_version": current_model_version,
        "model_loaded": model is not None,
        "latest_available_version": get_latest_model_version()
    }

@app.post("/predict")
def predict(
    params: InputParams,
    model_version: Optional[int] = Query(
        None,
        description="Specific model version to use for prediction. If not specified, uses the latest version."
    )
):
    """
    Predict median house value (MEDV) using the MLflow registered model
    
    Args:
        params: Input features for prediction
        model_version: Optional model version to use (defaults to latest)
        
    Returns:
        Dictionary with prediction value and metadata
    """
    try:
        # Determine which model version to use
        if model_version is None:
            # Use the latest version
            version_to_use = get_latest_model_version()
        else:
            version_to_use = model_version
        
        # Load the specified model version
        prediction_model, loaded_version = load_model_by_version(version_to_use)
        
        if prediction_model is None:
            raise HTTPException(
                status_code=503,
                detail=f"Model version {version_to_use} could not be loaded. Please ensure the model is registered in MLflow Registry."
            )
        
        # Convert input parameters to DataFrame (MLflow models expect DataFrame input)
        input_dict = params.model_dump()
        input_data = pd.DataFrame([input_dict])
        
        # Ensure correct data types (CHAS and RAD should be integers)
        input_data['CHAS'] = input_data['CHAS'].astype('int64')
        input_data['RAD'] = input_data['RAD'].astype('int64')
        input_data['TAX'] = input_data['TAX'].astype('int64')
        
        # Get prediction timestamp
        prediction_timestamp = datetime.now().isoformat()
        
        # Make prediction using the MLflow model
        prediction = prediction_model.predict(input_data)
        
        # Extract the prediction value
        prediction_value = float(prediction[0])
        
        result = {
            'prediction': prediction_value,
            'metadata': {
                'app_version': app.version,
                'model_version': loaded_version,
                'model_name': MODEL_NAME,
                'prediction_datetime': prediction_timestamp
            }
        }
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
