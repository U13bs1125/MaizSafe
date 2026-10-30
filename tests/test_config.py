from ews.config import load_project_config

def test_project_config():
    config = load_project_config()
    assert "project" in config
    assert "data" in config
    assert "training" in config
    assert "mlflow" in config
