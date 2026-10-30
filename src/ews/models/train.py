from pathlib import Path
import logging
import joblib
import mlflow
import mlflow.sklearn

from ews.models.evaluation import evaluate_classifier

logger = logging.getLogger(__name__)

def train_classifier(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    *,
    model_name: str,
    target: str,
    feature_set: str,
    params: dict | None = None,
    artifact_dir: str = "artifacts/models",
):
    params = params or {}

    with mlflow.start_run(run_name=f"{target}__{feature_set}__{model_name}"):
        mlflow.log_params({
            "target": target,
            "feature_set": feature_set,
            "model_name": model_name,
            **params,
        })

        model.fit(X_train, y_train)
        metrics = evaluate_classifier(model, X_test, y_test)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")

        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        model_path = artifact_dir / f"{target}_{model_name}.joblib"
        joblib.dump(model, model_path)
        mlflow.log_artifact(str(model_path))

        logger.info("MLflow run: %s", mlflow.active_run().info.run_id)

    return model, metrics
