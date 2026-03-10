from pathlib import Path

from fastapi import FastAPI, HTTPException

from api.schemas import DiabetesFeatures, PredictResponse
from api.service import DEFAULT_MODEL_PATH, DiabetesModelService


app = FastAPI(title="Diabetes Prediction API", version="1.0.0")
service = DiabetesModelService(model_path=DEFAULT_MODEL_PATH)


@app.get("/health")
def health() -> dict:
    model_exists = Path(service.model_path).exists()
    return {"status": "ok", "model_path": str(service.model_path), "model_exists": model_exists}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: DiabetesFeatures) -> dict:
    if not Path(service.model_path).exists():
        raise HTTPException(
            status_code=500,
            detail=(
                f"Modelo no encontrado en '{service.model_path}'. "
                "Ejecuta primero: python -m training.train"
            ),
        )
    return service.predict_one(payload.model_dump())

