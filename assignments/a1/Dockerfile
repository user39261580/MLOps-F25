# Use official Python runtime as base image
FROM python:3.11-slim

# Set working directory in container
WORKDIR /app

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY a1.py .
COPY model.py .
COPY lasso_model.pkl .

# Expose the port the app runs on
EXPOSE 80

# Command to run the application
CMD ["uvicorn", "a1:app", "--host", "0.0.0.0", "--port", "80"]
