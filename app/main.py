from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request

from sklearn.datasets import load_iris

from app.model_loader import ModelLoader

from app.schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse
)


# ---------------------------------
# 1. Get class names
# ---------------------------------

iris = load_iris()

SPECIES = iris.target_names.tolist()


# ---------------------------------
# 2. Load model during startup
# ---------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Starting ML application...")

    model_loader = ModelLoader()

    model_loader.load_model()

    app.state.model_loader = model_loader

    print("Application started successfully!")

    yield

    print("Shutting down ML application...")


# ---------------------------------
# 3. Initialize FastAPI
# ---------------------------------

app = FastAPI(
    title="Production ML API",
    description="Iris classification using MLflow",
    version="1.0.0",
    lifespan=lifespan
)


# ---------------------------------
# 4. Health endpoint
# ---------------------------------

@app.get("/health", response_model=HealthResponse)
def health(request: Request):

    loader = getattr(
        request.app.state,
        "model_loader",
        None
    )

    if loader is None or loader.model is None:

        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    return {
        "status": "healthy",
        "model_loaded": True,
        "model_name": loader.model_name,
        "model_version": loader.model_version
    }


# ---------------------------------
# 5. Prediction endpoint
# ---------------------------------

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(
    payload: PredictionRequest,
    request: Request
):

    loader = getattr(
        request.app.state,
        "model_loader",
        None
    )

    if loader is None or loader.model is None:

        raise HTTPException(
            status_code=503,
            detail="Model is unavailable"
        )

    # Convert request into model features
    features = [
        payload.sepal_length,
        payload.sepal_width,
        payload.petal_length,
        payload.petal_width
    ]

    # Generate prediction
    prediction = loader.predict(features)

    # Convert numeric class into species
    species = SPECIES[prediction]

    return {
        "request_id": str(uuid4()),
        "prediction": prediction,
        "species": species,
        "model_name": loader.model_name,
        "model_version": loader.model_version
    }
