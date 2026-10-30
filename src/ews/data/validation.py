import pandas as pd

REQUIRED_TARGETS = ["Afla", "Fum", "Ota", "Zea", "Don"]

def validate_dataframe(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Dataset is empty.")
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate columns detected: {duplicates}")

def validate_targets(df: pd.DataFrame, targets: list[str] | None = None) -> None:
    targets = targets or REQUIRED_TARGETS
    missing = [target for target in targets if target not in df.columns]
    if missing:
        raise ValueError(f"Missing target columns: {missing}")
