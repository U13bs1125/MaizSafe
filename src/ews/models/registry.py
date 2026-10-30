from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

def get_model(name: str, random_state: int = 42):
    if name == "random_forest":
        return RandomForestClassifier(random_state=random_state, n_jobs=-1)
    if name == "xgboost":
        return XGBClassifier(
            random_state=random_state,
            eval_metric="logloss",
            n_jobs=-1,
        )
    if name == "logistic_regression":
        return LogisticRegression(
            random_state=random_state,
            max_iter=5000,
        )
    raise ValueError(f"Unknown model: {name}")
