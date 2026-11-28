import os
import mlflow
import mlflow.sklearn

from mlflow import MlflowClient


# Model configuration
MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "iris-classifier"
)

MODEL_VERSION = os.getenv(
    "MODEL_VERSION",
    "1"
)

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:///mlflow.db"
)


import os
import mlflow.sklearn


class ModelLoader:
    def __init__(self):
        self.model = None
        self.model_name = os.getenv("MODEL_NAME", "iris-classifier")
        self.model_version = os.getenv("MODEL_VERSION", "1")
        self.model_path = os.getenv(
            "MODEL_PATH",
            "model_artifact/artifacts"
        )

    def load_model(self):
        print("Loading packaged ML model...")
        print("Model path:", self.model_path)

        self.model = mlflow.sklearn.load_model(self.model_path)

        print(
            f"Model loaded successfully: "
            f"{self.model_name} Version {self.model_version}"
        )

        return self.model

    def predict(self, features):
        if self.model is None:
            raise RuntimeError("Model is not loaded")

        prediction = self.model.predict([features])

        return int(prediction[0])