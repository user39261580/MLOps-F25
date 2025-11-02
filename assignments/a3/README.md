![Perplexity](https://img.shields.io/badge/perplexity-000000?style=for-the-badge&logo=perplexity&logoColor=088F8F)
![GitHub Copilot](https://img.shields.io/badge/github_copilot-8957E5?style=for-the-badge&logo=github-copilot&logoColor=white)

# A3: Monitoring and Observability

Building on the previous assignments, this project adds comprehensive monitoring and observability to the ML application using Prometheus, Grafana, and OpenTelemetry with Jaeger for distributed tracing.

## Summary

### What I did

- Instrumented the FastAPI application.
- Added custom metrics to track the API.
- Set up Grafana dashboards to visualize metrics.
- Integrated OpenTelemetry (OTel) instrumentation for distributed tracing.
- Configured Jaeger to collect and visualize traces.
- Containerized the entire monitoring stack (FastAPI, Prometheus, Grafana, Jaeger, MLflow) using Docker Compose.

### Easy part

- Setting up the Prometheus, Grafana and Jaeger integration using Docker Compose.
- Adding basic OpenTelemetry instrumentation to the FastAPI app.
- Adding custom metrics and spans.

### Hard part

- Ensuring all services communicate properly in the Docker network.
- Make the app can call MLflow through docker network. (MLflow 3.5+ added the DNS rebinding protection that caused connection issues in docker network)
- Make the dynamic model loading with MLflow work in docker. (model address issue, solely took me 6 hours to debug)

## Proof Screenshots

### Docker Containers Instantiated from Docker Compose

All services running together in Docker containers, including FastAPI, Prometheus, Grafana, Jaeger, and MLflow:

![docker containers instantiated from docker compose](./report/docker%20containers%20instantiated%20from%20docker%20compose.png)

### API Called from Swagger

The FastAPI Swagger UI showing successful API calls to the prediction endpoint:

![api called from swagger](./report/api%20called%20from%20swagger.png)

### MLFlow Running in Docker

MLflow running in Docker container, allowing FastAPI to load models dynamically from the model registry:

![MLFlow runned in docker that allowed fastapi load model dynamically](./report/MLFlow%20runned%20in%20docker%20that%20allowed%20fastapi%20load%20model%20dynamically.png)

### Custom Metrics in Prometheus

Prometheus showing the custom metrics:

![custom metrics in prometheus](./report/custom%20metrics%20in%20prometheus.png)

### Visualized Metrics in Grafana

Grafana dashboard displaying the custom metrics:

![visualized metrics in grafana](./report/visualized%20metrics%20in%20grafana.png)

### Trace Collected via OTLP in Jaeger UI

Jaeger UI showing distributed traces collected via OpenTelemetry Protocol (OTLP):

![trace collected via OTLP in jaeger ui](./report/trace%20collected%20via%20OTLP%20in%20jaeger%20ui.png)

## Citation of AI tool used

This work was completed with the assistance of Perplexity and GitHub Copilot:

- Perplexity was used to help understand monitoring concepts, and figuring out how to make mlflow work in docker.
- GitHub Copilot was used to help generate code snippets.
