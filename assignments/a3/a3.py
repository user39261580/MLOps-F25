"""
Assignment 3: FastAPI App with OpenTelemetry Observability

Integrates OpenTelemetry with Jaeger, Prometheus, and Grafana for comprehensive observability.
"""

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from pydantic import BaseModel
import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient
import pandas as pd
import numpy as np
import os
from datetime import datetime
from typing import Optional
import logging
import time
import sys

# Add parent directory to path to import train_and_register module
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import training functions from train_and_register
from train_and_register import (
    soft_threshold,
    compute_residuals,
    compute_rho_j,
    compute_cost_lasso,
    coordinate_descent_lasso,
    LassoModel
)

# OpenTelemetry imports
from opentelemetry import trace, metrics
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.requests import RequestsInstrumentor
from opentelemetry.instrumentation.logging import LoggingInstrumentor
from opentelemetry.exporter.prometheus import PrometheusMetricReader
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from prometheus_client import make_asgi_app

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ===== Read configuration from environment variables =====
OTEL_SERVICE_NAME = os.getenv("OTEL_SERVICE_NAME", "boston-housing-api")
OTEL_SERVICE_VERSION = os.getenv("OTEL_SERVICE_VERSION", "0.3.0")
OTEL_DEPLOYMENT_ENVIRONMENT = os.getenv("OTEL_DEPLOYMENT_ENVIRONMENT", "development")

# OTLP Traces endpoint (support both local and AWS)
OTEL_EXPORTER_OTLP_TRACES_ENDPOINT = os.getenv(
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    "http://localhost:4317"  # Default for local development
)

# Configure OpenTelemetry Resource
resource = Resource.create({
    "service.name": OTEL_SERVICE_NAME,
    "service.version": OTEL_SERVICE_VERSION,
    "deployment.environment": OTEL_DEPLOYMENT_ENVIRONMENT
})

# Configure Tracer Provider
trace.set_tracer_provider(TracerProvider(resource=resource))

# Create OTLP exporter (support both Jaeger and AWS X-Ray)
otlp_exporter = OTLPSpanExporter(
    endpoint=OTEL_EXPORTER_OTLP_TRACES_ENDPOINT,
    insecure=True  # For local development, enable TLS in production
)

trace.get_tracer_provider().add_span_processor(
    BatchSpanProcessor(otlp_exporter)
)
tracer = trace.get_tracer(__name__)

# Configure Metrics (Prometheus)
prometheus_reader = PrometheusMetricReader()
metrics.set_meter_provider(MeterProvider(
    resource=resource,
    metric_readers=[prometheus_reader]
))
meter = metrics.get_meter(__name__)

# ===== Define Custom Metrics =====
# Counters - Track number of occurrences
prediction_counter = meter.create_counter(
    "predictions_total",
    description="Total number of prediction requests made",
    unit="1"
)

prediction_success_counter = meter.create_counter(
    "predictions_successful_total",
    description="Total number of successful predictions",
    unit="1"
)

prediction_error_counter = meter.create_counter(
    "predictions_error_total",
    description="Total number of prediction errors",
    unit="1"
)

model_load_counter = meter.create_counter(
    "model_loads_total",
    description="Total number of model load attempts",
    unit="1"
)

model_load_success_counter = meter.create_counter(
    "model_loads_successful_total",
    description="Total number of successful model loads",
    unit="1"
)

model_load_failure_counter = meter.create_counter(
    "model_loads_failed_total",
    description="Total number of failed model loads",
    unit="1"
)

root_endpoint_counter = meter.create_counter(
    "root_endpoint_calls_total",
    description="Total number of calls to root endpoint",
    unit="1"
)

# Histograms - Track duration/latency distributions
prediction_duration_histogram = meter.create_histogram(
    "prediction_duration_seconds",
    description="Duration of prediction requests (including model load)",
    unit="s"
)

model_load_duration_histogram = meter.create_histogram(
    "model_load_duration_seconds",
    description="Duration of model loading from MLflow",
    unit="s"
)

prediction_value_histogram = meter.create_histogram(
    "prediction_value",
    description="Distribution of predicted house price values",
    unit="USD"
)


# MLflow configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "./mlruns")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
logger.info(f"MLflow tracking URI set to: {MLFLOW_TRACKING_URI}")

MODEL_NAME = "boston_housing_lasso_model"
DEFAULT_MODEL_VERSION = 1
_current_model_version = DEFAULT_MODEL_VERSION # Store current version globally

# Create observable gauge with callback
def model_version_callback(options):
    yield metrics.Observation(_current_model_version, {"model_name": MODEL_NAME})

# Gauges - Track current state (model version, load status)
current_model_version_gauge = meter.create_observable_gauge(
    "current_model_version",
    callbacks=[model_version_callback],
    description="Currently loaded model version",
    unit="1"
)


app = FastAPI(
    title="Assignment 3: API with MLflow Model Registry",
    description="Boston Housing Price Prediction API with full observability stack (Prometheus, Jaeger, Grafana)",
    version="0.3.0"
)

# ===== Instrument FastAPI and related libraries =====
FastAPIInstrumentor.instrument_app(app)
RequestsInstrumentor().instrument()
LoggingInstrumentor().instrument()

# Mount Prometheus metrics endpoint
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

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
    load_start_time = time.time()
    
    # ===== Track model load attempt =====
    model_load_counter.add(1, {"model_name": MODEL_NAME})
    
    with tracer.start_as_current_span("model_loading") as span:
        try:
            if version is None:
                version = get_latest_model_version()
            
            span.set_attribute("model.name", MODEL_NAME)
            span.set_attribute("model.version", version)
            
            model_uri = f"models:/{MODEL_NAME}/{version}"
            logger.info(f"Loading model from MLflow Registry: {model_uri}")
            
            loaded_model = mlflow.pyfunc.load_model(model_uri)
            logger.info(f"Model loaded successfully from {model_uri}")
            
            # ===== Track successful model load =====
            model_load_success_counter.add(1, {"model_name": MODEL_NAME, "version": str(version)})
            load_duration = time.time() - load_start_time
            model_load_duration_histogram.record(load_duration, {"model_name": MODEL_NAME})
            _current_model_version = version # Update the global to trigger gauge update
            
            span.set_attribute("model.load_success", True)
            span.set_attribute("model.load_duration_seconds", load_duration)
            
            return loaded_model, version
            
        except Exception as e:
            logger.error(f"Error loading model version {version}: {e}")
            
            # ===== Track failed model load =====
            model_load_failure_counter.add(1, {"model_name": MODEL_NAME, "version": str(version)})
            load_duration = time.time() - load_start_time
            model_load_duration_histogram.record(load_duration, {"model_name": MODEL_NAME, "status": "failed"})
            
            span.set_attribute("model.load_success", False)
            span.set_attribute("error.message", str(e))
            
            return None, None

# Load default model on startup
model, current_model_version = load_model_by_version(DEFAULT_MODEL_VERSION)

# ===== Input Model =====
class InputParams(BaseModel):
    CRIM: float
    ZN: float
    INDUS: float
    CHAS: int
    NOX: float
    RM: float
    AGE: float
    DIS: float
    RAD: int
    TAX: int
    PTRATIO: float
    B: float
    LSTAT: float

# ===== API Endpoints =====
@app.get("/")
def root():
    """Root endpoint with API information"""
    with tracer.start_as_current_span("root_endpoint") as span:
        # ===== Track root endpoint call =====
        root_endpoint_counter.add(1)
        
        latest_version = get_latest_model_version()
        span.set_attribute("model.latest_version", latest_version)
        span.set_attribute("model.current_version", current_model_version)
        
        return {
            "message": "Boston Housing Price Prediction API",
            "app_version": app.version,
            "model_name": MODEL_NAME,
            "default_model_version": current_model_version,
            "model_loaded": model is not None,
            "latest_available_version": latest_version,
            "mlflow_tracking_uri": MLFLOW_TRACKING_URI,
            "endpoints": {
                "predict": "/predict - Make house price predictions",
                "train": "/train - Train and register a new model",
                "debug": "/debug/mlflow - Debug MLflow connectivity",
                "metrics": "/metrics - Prometheus metrics",
                "docs": "/docs - Interactive API documentation"
            }
        }

@app.get("/debug/mlflow")
def debug_mlflow():
    """Debug endpoint to check MLflow connectivity"""
    import requests
    from typing import Any
    
    debug_info: dict[str, Any] = {
        "mlflow_tracking_uri": MLFLOW_TRACKING_URI,
        "model_name": MODEL_NAME,
    }
    
    try:
        # Test 1: Check if MLflow server is reachable
        mlflow_url = MLFLOW_TRACKING_URI.replace("http://", "http://")
        health_response = requests.get(f"{mlflow_url}/health", timeout=5)
        debug_info["mlflow_server_reachable"] = True
        debug_info["mlflow_health_status"] = health_response.status_code
    except Exception as e:
        debug_info["mlflow_server_reachable"] = False
        debug_info["mlflow_connection_error"] = str(e)
    
    try:
        # Test 2: Try to get registered model via REST API
        api_url = f"{MLFLOW_TRACKING_URI}/api/2.0/mlflow/registered-models/get"
        params = {"name": MODEL_NAME}
        api_response = requests.get(api_url, params=params, timeout=5)
        debug_info["rest_api_status"] = api_response.status_code
        if api_response.status_code == 200:
            debug_info["rest_api_response"] = api_response.json()
        else:
            debug_info["rest_api_error"] = api_response.text
    except Exception as e:
        debug_info["rest_api_error"] = str(e)
    
    try:
        # Test 3: Try using MLflow Python client
        versions = mlflow_client.search_model_versions(f"name='{MODEL_NAME}'")
        debug_info["python_client_success"] = True
        debug_info["python_client_versions_found"] = len(versions)
        if versions:
            debug_info["python_client_versions"] = [
                {"version": v.version, "status": v.current_stage} for v in versions
            ]
    except Exception as e:
        debug_info["python_client_error"] = str(e)
    
    return debug_info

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
    prediction_start_time = time.time()
    
    with tracer.start_as_current_span("prediction_request") as span:
        try:
            # ===== Track prediction attempt =====
            prediction_counter.add(1, {"model_name": MODEL_NAME})
            
            # Determine which model version to use
            if model_version is None:
                version_to_use = get_latest_model_version()
            else:
                version_to_use = model_version
            
            span.set_attribute("model.version_used", version_to_use)
            
            # Load the specified model version
            prediction_model, loaded_version = load_model_by_version(version_to_use)
            
            if prediction_model is None:
                # ===== Track prediction error =====
                prediction_error_counter.add(1, {
                    "model_name": MODEL_NAME,
                    "error_type": "model_not_loaded"
                })
                
                prediction_duration = time.time() - prediction_start_time
                prediction_duration_histogram.record(prediction_duration, {
                    "status": "failed",
                    "error_type": "model_not_loaded"
                })
                
                raise HTTPException(
                    status_code=503,
                    detail=f"Model version {version_to_use} could not be loaded."
                )
            
            # Convert input parameters to DataFrame
            input_dict = params.model_dump()
            input_data = pd.DataFrame([input_dict])
            
            # Ensure correct data types
            input_data['CHAS'] = input_data['CHAS'].astype('int64')
            input_data['RAD'] = input_data['RAD'].astype('int64')
            input_data['TAX'] = input_data['TAX'].astype('int64')
            
            prediction_timestamp = datetime.now().isoformat()
            
            # Make prediction
            prediction = prediction_model.predict(input_data)
            prediction_value = float(prediction[0])
            
            # ===== Track successful prediction =====
            prediction_success_counter.add(1, {
                "model_name": MODEL_NAME,
                "model_version": str(loaded_version)
            })
            
            prediction_duration = time.time() - prediction_start_time
            prediction_duration_histogram.record(prediction_duration, {
                "status": "success",
                "model_version": str(loaded_version)
            })
            
            # Record the predicted value
            prediction_value_histogram.record(prediction_value, {
                "model_version": str(loaded_version)
            })
            
            # Set span attributes for tracing
            span.set_attribute("prediction.value", prediction_value)
            span.set_attribute("prediction.duration_seconds", prediction_duration)
            span.set_attribute("prediction.status", "success")
            span.set_attribute("model.version", int(loaded_version) if loaded_version else 0)
            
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
            logger.error(f"Prediction error: {str(e)}")
            
            # ===== Track prediction error =====
            prediction_error_counter.add(1, {
                "model_name": MODEL_NAME,
                "error_type": "prediction_exception"
            })
            
            prediction_duration = time.time() - prediction_start_time
            prediction_duration_histogram.record(prediction_duration, {
                "status": "failed",
                "error_type": "prediction_exception"
            })
            
            span.set_attribute("prediction.status", "error")
            span.set_attribute("error.message", str(e))
            
            raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# ===== Training Metrics =====
training_counter = meter.create_counter(
    "training_jobs_total",
    description="Total number of training job requests",
    unit="1"
)

training_success_counter = meter.create_counter(
    "training_jobs_successful_total",
    description="Total number of successful training jobs",
    unit="1"
)

training_error_counter = meter.create_counter(
    "training_jobs_failed_total",
    description="Total number of failed training jobs",
    unit="1"
)

training_duration_histogram = meter.create_histogram(
    "training_duration_seconds",
    description="Duration of model training jobs",
    unit="s"
)

# ===== Training Input Model =====
class TrainingParams(BaseModel):
    iterations: int = 1000
    lambda_: float = 1e-4
    tolerance: float = 1e-4
    test_size: float = 0.2
    random_state: int = 42
    data_path: Optional[str] = None  # Optional custom data path

# ===== Training Endpoint =====
@app.post("/train")
def train_model(params: TrainingParams, background_tasks: BackgroundTasks = None):
    """
    Train a new Lasso regression model and register it to MLflow Model Registry
    
    Args:
        params: Training hyperparameters
        background_tasks: Optional background task runner (for async training)
    
    Returns:
        Dictionary with training job information
    """
    training_start_time = time.time()
    
    with tracer.start_as_current_span("training_request") as span:
        try:
            # ===== Track training attempt =====
            training_counter.add(1, {"model_name": MODEL_NAME})
            
            span.set_attribute("training.iterations", params.iterations)
            span.set_attribute("training.lambda", params.lambda_)
            span.set_attribute("training.tolerance", params.tolerance)
            
            # Determine data path
            if params.data_path:
                data_path = params.data_path
            else:
                # Try Docker path first, then fall back to local development path
                docker_data_path = "/app/data/Boston_Housing.xlsx"
                local_data_path = os.path.join(os.path.dirname(__file__), "..", "a0", "Boston_Housing.xlsx")
                
                if os.path.exists(docker_data_path):
                    data_path = docker_data_path
                elif os.path.exists(local_data_path):
                    data_path = local_data_path
                else:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Data file not found at {docker_data_path} or {local_data_path}"
                    )
            
            if not os.path.exists(data_path):
                raise HTTPException(
                    status_code=404,
                    detail=f"Data file not found at {data_path}"
                )
            
            logger.info(f"Starting model training with params: {params.model_dump()}")
            logger.info(f"Loading data from: {data_path}")
            
            # Load data
            data = pd.read_excel(data_path)
            
            # Split up predictors and target
            y = data['MEDV']
            X = data.drop(columns=['MEDV'])
            
            # Split data into training and testing sets
            from sklearn.preprocessing import StandardScaler
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import mean_squared_error, r2_score
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=params.test_size, random_state=params.random_state
            )
            standard_scaler = StandardScaler()
            X_train_norm = standard_scaler.fit_transform(X_train)
            X_test_norm = standard_scaler.transform(X_test)
            
            # Initialize parameters
            w_init = np.zeros(X_train_norm.shape[1])
            b_init = 0.0
            
            # Start MLflow run
            mlflow.set_experiment(experiment_id="901016894897440333")
            with mlflow.start_run(run_name=f"lasso_training_api_{datetime.now().strftime('%Y%m%d_%H%M%S')}") as run:
                logger.info(f"MLflow run started: {run.info.run_id}")
                
                # Log parameters
                mlflow.log_param("iterations", params.iterations)
                mlflow.log_param("lambda", params.lambda_)
                mlflow.log_param("tolerance", params.tolerance)
                mlflow.log_param("test_size", params.test_size)
                mlflow.log_param("random_state", params.random_state)
                
                # Train the model
                logger.info("Training model...")
                w_lasso, b_lasso, J_hist_lasso = coordinate_descent_lasso(
                    X_train_norm, y_train, w_init, b_init, 
                    compute_cost_lasso, params.lambda_, params.iterations, params.tolerance
                )
                
                logger.info(f"Training completed. Final cost: {J_hist_lasso[-1]:.4f}")
                
                # Make predictions
                y_train_pred = np.dot(X_train_norm, w_lasso) + b_lasso
                y_test_pred = np.dot(X_test_norm, w_lasso) + b_lasso
                
                # Calculate metrics
                train_mse = mean_squared_error(y_train, y_train_pred)
                test_mse = mean_squared_error(y_test, y_test_pred)
                train_r2 = r2_score(y_train, y_train_pred)
                test_r2 = r2_score(y_test, y_test_pred)
                
                logger.info(f"Training MSE: {train_mse:.4f}, Test MSE: {test_mse:.4f}")
                logger.info(f"Training R2: {train_r2:.4f}, Test R2: {test_r2:.4f}")
                
                # Log metrics
                mlflow.log_metric("train_mse", train_mse)
                mlflow.log_metric("test_mse", test_mse)
                mlflow.log_metric("train_r2", train_r2)
                mlflow.log_metric("test_r2", test_r2)
                mlflow.log_metric("final_cost", J_hist_lasso[-1])
                
                # Log weights as parameters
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
                from mlflow.models import infer_signature
                signature = infer_signature(X_train, y_train_pred)
                
                # Log the model with MLflow
                mlflow.pyfunc.log_model(
                    artifact_path="model",
                    python_model=lasso_model,
                    signature=signature,
                    input_example=X_train.iloc[:5]
                )
                
                logger.info(f"Model logged in run: {run.info.run_id}")
                
                # Register the model to MLflow Model Registry
                model_uri = f"runs:/{run.info.run_id}/model"
                
                logger.info(f"Registering model '{MODEL_NAME}' to MLflow Model Registry...")
                model_version = mlflow.register_model(
                    model_uri=model_uri,
                    name=MODEL_NAME
                )
                
                logger.info(f"Model registered successfully! Version: {model_version.version}")
                
                # Transition to "Staging" stage
                mlflow_client.transition_model_version_stage(
                    name=MODEL_NAME,
                    version=model_version.version,
                    stage="Staging"
                )
                logger.info(f"Model version {model_version.version} transitioned to 'Staging' stage")
                
                # ===== Track successful training =====
                training_success_counter.add(1, {
                    "model_name": MODEL_NAME,
                    "model_version": str(model_version.version)
                })
                
                training_duration = time.time() - training_start_time
                training_duration_histogram.record(training_duration, {
                    "status": "success",
                    "model_version": str(model_version.version)
                })
                
                span.set_attribute("training.status", "success")
                span.set_attribute("training.duration_seconds", training_duration)
                span.set_attribute("model.version", model_version.version)
                span.set_attribute("training.final_cost", J_hist_lasso[-1])
                span.set_attribute("training.test_mse", test_mse)
                span.set_attribute("training.test_r2", test_r2)
                
                return {
                    'status': 'success',
                    'message': 'Model trained and registered successfully',
                    'run_id': run.info.run_id,
                    'model_name': MODEL_NAME,
                    'model_version': model_version.version,
                    'model_stage': 'Staging',
                    'metrics': {
                        'train_mse': train_mse,
                        'test_mse': test_mse,
                        'train_r2': train_r2,
                        'test_r2': test_r2,
                        'final_cost': J_hist_lasso[-1]
                    },
                    'training_duration_seconds': training_duration,
                    'timestamp': datetime.now().isoformat()
                }
                
        except HTTPException:
            raise
        
        except Exception as e:
            logger.error(f"Training error: {str(e)}", exc_info=True)
            
            # ===== Track training error =====
            training_error_counter.add(1, {
                "model_name": MODEL_NAME,
                "error_type": type(e).__name__
            })
            
            training_duration = time.time() - training_start_time
            training_duration_histogram.record(training_duration, {
                "status": "failed",
                "error_type": type(e).__name__
            })
            
            span.set_attribute("training.status", "error")
            span.set_attribute("error.message", str(e))
            span.set_attribute("error.type", type(e).__name__)
            
            raise HTTPException(status_code=500, detail=f"Training error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
