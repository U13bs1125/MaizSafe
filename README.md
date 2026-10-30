# Mycotoxin Early Warning System (EWS)

Phase 1 starter repository for a production-oriented ML early warning system.

This version runs locally in VS Code and includes:
- configuration-driven project
- data loading and validation
- feature engineering entry point
- model training
- MLflow experiment tracking
- FastAPI prediction service
- browser interface for the API
- API tests
- Docker starter
- CLI commands
- local artifact storage

## 1. Create/activate the environment

Windows PowerShell:

```powershell
python -m venv venv310
.\venv310\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## 2. Start the API

```powershell
uvicorn ews.api.main:app --reload
```

Open:
- http://127.0.0.1:8000/
- http://127.0.0.1:8000/docs
- http://127.0.0.1:8000/redoc

The root page contains a simple EWS interface where you can enter environmental/agronomic inputs and obtain a demonstration risk response.

## 3. Run tests

```powershell
pytest
```

## 4. Run the training skeleton

Place your real data at:

```text
data/raw/mycotoxin_data.csv
```

Then:

```powershell
python scripts/train.py --target Afla
```

IMPORTANT: the training script currently contains a clearly marked baseline target-handling assumption. Replace it with the scientifically defined target construction and feature pipeline before using real research results.

## 5. MLflow

```powershell
mlflow ui
```

Open:

http://127.0.0.1:5000

## 6. Docker

Build:

```powershell
docker build -f api/Dockerfile -t mycotoxin-ews .
```

Run:

```powershell
docker run --rm -p 8000:8000 mycotoxin-ews
```

Then open:

http://127.0.0.1:8000/

## Architecture

```text
VS Code
  |
  +-- configs/
  +-- src/ews/
  +-- tests/
  +-- scripts/
  |
  +-- MLflow
  |
  +-- FastAPI
  |
  +-- Docker
  |
  +-- Git/GitHub
  |
  +-- later: Azure ML + Azure Storage + CI/CD
```
