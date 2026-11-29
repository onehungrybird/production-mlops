
import mlflow
import mlflow.sklearn

from pathlib import Path


# 1. Configure MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")


# 2. Identify registered V2 model
model_uri = "models:/iris-classifier/3"

# 3. Define separate artifact destination
output_path = Path("model_artifact_v2/artifacts")

if output_path.exists():
    raise FileExistsError(
        f"Artifact already exists: {output_path}. "
        "Do not overwrite an existing model artifact."
    )


# 4. Load registered model from MLflow
print("Loading registered Model V2...")

model = mlflow.sklearn.load_model(model_uri)

model_info = mlflow.models.get_model_info(model_uri)

print("Model loaded successfully")


# 5. Export model into independent directory
output_path.parent.mkdir(parents=True, exist_ok=True)

mlflow.sklearn.save_model(
    sk_model=model,
    path=str(output_path),
    signature=model_info.signature,
    serialization_format="skops",
    skops_trusted_types=[
        "sklearn.tree._tree.Tree"
    ]
)

print("Model V2 exported successfully!")
print("Artifact location:", output_path)
