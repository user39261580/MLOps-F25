# Use official Python runtime as base image
FROM python:3.13-slim

# Set working directory in container
WORKDIR /app

# Install system dependencies (curl for healthcheck)
RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

# Copy requirements file FIRST (before app code) for better cache utilization
COPY requirements.txt .

# Install Python dependencies (exclude Windows-only packages)
# This layer will be cached if requirements.txt hasn't changed
RUN pip install --no-cache-dir -r requirements.txt --ignore-installed pywin32 || \
    (grep -v "pywin32" requirements.txt > requirements_linux.txt && \
    pip install --no-cache-dir -r requirements_linux.txt)

# Create directory for data and MLflow artifacts
RUN mkdir -p /app/data mlruns

# Copy application files (this layer will be rebuilt when a3.py changes)
COPY a3.py .
COPY train_and_register.py .

# Copy Boston Housing dataset
# Note: Before building, copy the data file from a0 to a3 directory:
# On Windows: Copy-Item ..\a0\Boston_Housing.xlsx .
# On Linux/Mac: cp ../a0/Boston_Housing.xlsx .
COPY Boston_Housing.xlsx /app/data/

# Expose the port the app runs on
EXPOSE 8000

# Command to run the application
CMD ["uvicorn", "a3:app", "--host", "0.0.0.0", "--port", "8000"]
