
from unittest.mock import MagicMock

import pytest

from app.model_loader import ModelLoader


def test_model_prediction():

    # Arrange: create model loader
    loader = ModelLoader()

    # Mock the ML model
    loader.model = MagicMock()

    # Configure mock prediction
    loader.model.predict.return_value = [0]

    # Act: make prediction
    result = loader.predict([5.1, 3.5, 1.4, 0.2])

    # Assert: validate result
    assert result == 0

    # Verify model was called
    loader.model.predict.assert_called_once_with(
        [[5.1, 3.5, 1.4, 0.2]]
    )


def test_prediction_without_model():

    # Arrange
    loader = ModelLoader()

    # Act + Assert
    with pytest.raises(
        RuntimeError,
        match="Model is not loaded"
    ):

        loader.predict([5.1, 3.5, 1.4, 0.2])
