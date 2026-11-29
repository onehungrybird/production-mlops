import os
import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# ---------------------------------------
# 1. MLflow configuration
# ---------------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("iris-classification")


# ---------------------------------------
# 2. Load dataset
# ---------------------------------------

iris = load_iris()

X = iris.data
y = iris.target

print("Dataset shape:", X.shape)


# ---------------------------------------
# 3. Reproduce the original data split
# ---------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ---------------------------------------
# 4. Load existing Model V1
# ---------------------------------------

model_v1_path = "model_artifact/artifacts"

model_v1 = mlflow.sklearn.load_model(model_v1_path)

print("\nModel V1 loaded successfully")


# ---------------------------------------
# 5. Define Model V2
# ---------------------------------------

model_v2 = RandomForestClassifier(
    n_estimators=200,
    max_depth=3,
    random_state=42
)


# ---------------------------------------
# 6. Train Model V2
# ---------------------------------------

model_v2.fit(X_train, y_train)

print("Model V2 training completed")


# ---------------------------------------
# 7. Evaluate both models
# ---------------------------------------

pred_v1 = model_v1.predict(X_test)

pred_v2 = model_v2.predict(X_test)


def evaluate_model(name, y_true, predictions):

    metrics = {
        "accuracy": accuracy_score(y_true, predictions),
        "precision_macro": precision_score(
            y_true, predictions, average="macro"
        ),
        "recall_macro": recall_score(
            y_true, predictions, average="macro"
        ),
        "f1_macro": f1_score(
            y_true, predictions, average="macro"
        )
    }

    print(f"\n{name} Evaluation")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print(
        classification_report(
            y_true,
            predictions,
            target_names=iris.target_names
        )
    )

    return metrics


metrics_v1 = evaluate_model(
    "MODEL V1",
    y_test,
    pred_v1
)

metrics_v2 = evaluate_model(
    "MODEL V2",
    y_test,
    pred_v2
)


# ---------------------------------------
# 8. Compare models
# ---------------------------------------

print("\n========== MODEL COMPARISON ==========")

for metric in metrics_v1:

    difference = metrics_v2[metric] - metrics_v1[metric]

    print(
        f"{metric}: "
        f"V1={metrics_v1[metric]:.4f}, "
        f"V2={metrics_v2[metric]:.4f}, "
        f"Difference={difference:+.4f}"
    )


# ---------------------------------------
# 9. Log V2 experiment in MLflow
# ---------------------------------------

signature = infer_signature(
    X_train,
    model_v2.predict(X_train)
)

with mlflow.start_run(run_name="iris-randomforest-v2") as run:

    mlflow.log_param("model_type", "RandomForestClassifier")
    mlflow.log_param("model_version", "V2")
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", 3)
    mlflow.log_param("random_state", 42)

    mlflow.log_metrics(metrics_v2)

    model_info = mlflow.sklearn.log_model(
        sk_model=model_v2,
        name="iris_model_v2",
        signature=signature,
        input_example=X_train[:3],
        registered_model_name="iris-classifier",
        skops_trusted_types=[
            "sklearn.tree._tree.Tree"
        ]
    )

    print("\nMLflow Run ID:", run.info.run_id)

    print("Model URI:", model_info.model_uri)

    print("Model V2 registered successfully!")

print("\nTraining and evaluation pipeline completed.")
