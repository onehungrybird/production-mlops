import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# -----------------------------------
# 1. Configure MLflow
# -----------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("iris-classification")


# -----------------------------------
# 2. Load dataset
# -----------------------------------

iris = load_iris()

X = iris.data
y = iris.target

print("Dataset shape:", X.shape)
print("Target classes:", iris.target_names)


# -----------------------------------
# 3. Train-test split
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# -----------------------------------
# 4. Define model
# -----------------------------------

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)


# -----------------------------------
# 5. Start MLflow experiment
# -----------------------------------

with mlflow.start_run() as run:

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Evaluation
    accuracy = accuracy_score(y_test, predictions)

    print("Model Accuracy:", accuracy)

    print(
        classification_report(
            y_test,
            predictions,
            target_names=iris.target_names
        )
    )

    # -----------------------------------
    # 6. Log parameters
    # -----------------------------------

    mlflow.log_param("model_type", "RandomForestClassifier")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 5)

    # -----------------------------------
    # 7. Log metrics
    # -----------------------------------

    mlflow.log_metric("accuracy", accuracy)

    # -----------------------------------
    # 8. Log model signature
    # -----------------------------------

    signature = infer_signature(
        X_train,
        model.predict(X_train)
    )

    # -----------------------------------
    # 9. Register model
    # -----------------------------------

    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        name="iris_model",
        signature=signature,
        input_example=X_train[:3],
        registered_model_name="iris-classifier",
        skops_trusted_types=[
            "sklearn.tree._tree.Tree"
        ]
    )

    print("Run ID:", run.info.run_id)

    print("Model URI:", model_info.model_uri)

    print("Model registered successfully!")
