![Perplexity](https://img.shields.io/badge/perplexity-000000?style=for-the-badge&logo=perplexity&logoColor=088F8F)
![GitHub Copilot](https://img.shields.io/badge/github_copilot-8957E5?style=for-the-badge&logo=github-copilot&logoColor=white)

# A2: Tracking ML Jobs

Now that we have a single model in "production", we want to evolve the system to allow us to iterate on that model. This involves putting some processes and automation in place to allow us to do this in a consistent, error-free manner. We'll start by setting up a model registry to help us manage the models, and put testing in place to find errors as early in the dev process as possible.

## Summary

### What I did

- Implemented MLflow tracking to log model training runs with parameters, metrics, and artifacts.
- Set up a Model Registry to manage model versions and lifecycle.
- Updated the prediction API to load models from the MLflow registry based on input parameters.
- Created unit tests to validate model training and registration functionality.
- Implemented Pydantic models for API input validation.

### Easy part

- Creating Pydantic models for structured input validation.

### Hard part

- Understanding the MLflow Model Registry concepts and workflow.
- Setting up MLflow tracking and logging metrics during training.
- Configuring the model loading mechanism to work with the registry.

## Implementation Screenshots

### Updated API Documentation

The FastAPI Swagger UI showing the updated predict endpoint with model selection feature:

![Updated API in Swagger](./report/Updated%20API%20in%20Swagger.png)

### Input Parameter with Pydantic

Implementation of input parameters using Pydantic models:

![Input parameter with pydantic](./report/Input%20parameter%20with%20pydantic.png)

### Predict API Input Setup

Code implementation showing optional model version selection parameter:

![Predict API input setup in code](./report/Predict%20API%20input%20setup%20in%20code.png)

### Model Loading Based on Input

Code showing how the model is loaded from MLflow registry based on input parameters:

![Code that load model based on input](./report/Code%20that%20load%20model%20based%20on%20input.png)

### Model Registry in MLflow

The registered model in MLflow showing version management:

![Model in mlflow](./report/Model%20in%20mlflow.png)

### Experiment History in MLflow

MLflow experiment tracking showing the history of training runs:

![Experiment history that generate model in mlflow](./report/Experiment%20history%20that%20generate%20model%20in%20mlflow.png)

## Citation of AI tool used

This work was completed with the assistance of Perplexity and GitHub Copilot:

- Perplexity was used to help understand concepts and provide detailed explanations.
- GitHub Copilot was used to help generate code snippets and provide suggestions.
