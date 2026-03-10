from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd


DEFAULT_MODEL_PATH = Path("model/pipeline.joblib")


class DiabetesModelService:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        self.model_path = model_path
        self._model: Any | None = None

    def load(self) -> None:
        if self._model is None:
            self._model = joblib.load(self.model_path)

    def predict_one(self, features: dict) -> dict:
        self.load()

        x = pd.DataFrame([features])
        pred = int(self._model.predict(x)[0])

        proba = None
        if hasattr(self._model, "predict_proba"):
            proba = float(self._model.predict_proba(x)[0][1])
        else:
            proba = float("nan")

        label = "Diabetes" if pred == 1 else "No diabetes"
        return {
            "prediction": pred,
            "label": label,
            "probability_diabetes": proba,
        }

