from __future__ import annotations
import argparse
import logging
import mlflow
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from ews.config import load_project_config, load_threshold_config, load_feature_config
from ews.data.load import load_csv
from ews.data.validation import validate_dataframe, validate_targets
from ews.features.pipeline import build_features
from ews.logging_utils import setup_logging
from ews.models.registry import get_model
from ews.models.train import train_classifier

logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Train Mycotoxin EWS models.")
    parser.add_argument("--target", default="Afla",
                        choices=["Afla","Fum","all"])
    parser.add_argument("--feature-set", default="agronomic",
                        choices= ["agronomic","climatic","soil","all"])
    parser.add_argument("--model", default="xgboost",
                        choices=["xgboost","random_forest","logistic_regression"])
    parser.add_argument("--test-size", type=float, default=None)
    parser.add_argument("--random-state", type=int, default=None)
    return parser.parse_args()

def main():
    setup_logging()
    args = parse_args()
    config = load_project_config()
    config2 = load_threshold_config()
    config3 = load_feature_config()
    random_state = args.random_state if args.random_state is not None else config["project"]["random_state"]
    test_size = args.test_size if args.test_size is not None else config["training"]["test_size"]

    df = load_csv(config["data"]["input_path"])
    validate_dataframe(df)
    targets = config["data"]["targets"]
    validate_targets(df, targets)
    df = build_features(df)

    featureset= args.feature_set
    feature_group = config3["feature_groups"][featureset]["columns"] 

    selected_targets = targets if args.target == "all" else [args.target]
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    for target in selected_targets:
        y = df[target]

        threshold = config2['targets'][target]['threshold']
        y = np.where(y>threshold, 1, 0)
        X = df.drop(columns=targets)
        X = X[feature_group]

        # Ccatigorize categorical variables
        X = pd.get_dummies(X, drop_first= True, dtype= int)
        # Save the exact feature columns used during training
        feature_columns = X.columns.tolist()

        import json
        feature_path = Path(config["artifacts"]["models"]) / f"{target}_{args.model}_features.json"
        with open(feature_path, "w") as f:
            json.dump(feature_columns, f, indent=4)

        
        if X.empty:
            raise ValueError("No numeric predictor columns found.")
    

       
        y = y.astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size,
            random_state=random_state, stratify=y
        )
        model = get_model(args.model, random_state=random_state)
        model, metrics = train_classifier(
            model, X_train, X_test, y_train, y_test,
            model_name=args.model, target=target,
            feature_set= featureset,
            params={"random_state": random_state, "test_size": test_size},
            artifact_dir=config["artifacts"]["models"],
        )
        logger.info(
            "%s | %s | %s | F1=%.4f | ROC-AUC=%.4f",
            target, args.feature_set, args.model, metrics["f1"],
            metrics.get("roc_auc", float("nan"))
        )

if __name__ == "__main__":
    main()
