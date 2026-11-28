FROM python:3.11-slim

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/

# Copy trained ML model
COPY model_artifact/ ./model_artifact/

# Configure environment
ENV MODEL_NAME=iris-classifier
ENV MODEL_VERSION=1
ENV MODEL_PATH=/app/model_artifact/artifacts
ENV PYTHONUNBUFFERED=1

# Expose FastAPI port
EXPOSE 8000

# Start FastAPI application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]