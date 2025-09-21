from fastapi import FastAPI
from pydantic import BaseModel
from model import predict_medv

app = FastAPI()

class InputParams(BaseModel):
    CRIM: float
    ZN: float
    INDUS: float
    CHAS: float
    NOX: float
    RM: float
    AGE: float
    DIS: float
    RAD: float
    TAX: float
    PTRATIO: float
    B: float
    LSTAT: float

@app.post("/predict")
def predict(params: InputParams):
    # Convert input parameters to dictionary
    input_features = params.model_dump()
    
    # Get prediction using the trained Lasso model
    prediction = predict_medv(input_features)
    
    result = {'prediction': prediction}
    return result
