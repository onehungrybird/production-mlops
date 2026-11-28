
from unittest.mock import MagicMock

import pytest

from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():

    # Mock model loader
    mock_loader = MagicMock()

    mock_loader.model = MagicMock()

    mock_loader.model_name = "iris-classifier"

    mock_loader.model_version = "1"

    mock_loader.predict.return_value = 0

    # Inject mock into application state
    app.state.model_loader = mock_loader

    # Create test client without running lifespan
    with TestClient(
        app,
        raise_server_exceptions=False
    ) as test_client:

        yield test_client

    # Clean up
    del app.state.model_loader


def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"

    assert data["model_loaded"] is True

    assert data["model_name"] == "iris-classifier"

    assert data["model_version"] == "1"


def test_prediction_endpoint(client):

    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] == 0

    assert data["species"] == "setosa"

    assert data["model_name"] == "iris-classifier"

    assert data["model_version"] == "1"

    assert "request_id" in data


def test_invalid_prediction_request(client):

    payload = {
        "sepal_length": "hello",
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_negative_feature_value(client):

    payload = {
        "sepal_length": -5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_model_unavailable(client):

    # Remove model from loader
    app.state.model_loader.model = None

    response = client.get("/health")

    assert response.status_code == 503
