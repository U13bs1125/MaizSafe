from pathlib import Path
import yaml

def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}

def load_project_config() -> dict:
    return load_yaml("configs/base.yaml")

def load_model_config() -> dict:
    return load_yaml("configs/models.yaml")

def load_feature_config() -> dict:
    return load_yaml("configs/features.yaml")

def load_threshold_config() -> dict:
    return load_yaml("configs/thresholds.yaml")
