# app.py - API de inferencia del modelo Iris (FastAPI + Pydantic)
import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import mlflow
import mlflow.sklearn
from fastapi import FastAPI
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
RUN_ID = os.getenv("RUN_ID", "a437dcaf51e14aef813a89c84de73f38")
MODEL_URI = os.getenv("MODEL_URI", f"runs:/{RUN_ID}/iris_model")

SPECIES = {0: "setosa", 1: "versicolor", 2: "virginica"}

state = {}


# ---------- Logs estructurados (una línea JSON por evento) ----------
class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
        }
        if isinstance(record.msg, dict):
            payload.update(record.msg)
        else:
            payload["message"] = record.getMessage()
        return json.dumps(payload, ensure_ascii=False)


logger = logging.getLogger("iris_api")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)


class IrisInput(BaseModel):
    """Contrato de entrada: data_contract.json v1.1.0"""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={
            "example": {
                "sepal length (cm)": 5.1,
                "sepal width (cm)": 3.5,
                "petal length (cm)": 1.4,
                "petal width (cm)": 0.2,
            }
        },
    )

    sepal_length: float = Field(alias="sepal length (cm)", ge=3.0, le=9.0)
    sepal_width: float = Field(alias="sepal width (cm)", ge=1.0, le=6.0)
    petal_length: float = Field(alias="petal length (cm)", ge=0.5, le=8.0)
    petal_width: float = Field(alias="petal width (cm)", ge=0.1, le=3.5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(TRACKING_URI)

    # El modelo se carga una sola vez, al iniciar la API
    state["model"] = mlflow.sklearn.load_model(MODEL_URI)

    # Metadatos del modelo, consultados una sola vez desde MLflow
    run = MlflowClient().get_run(RUN_ID)
    trained_at = datetime.fromtimestamp(run.info.start_time / 1000, tz=timezone.utc)
    state["info"] = {
        "model_name": "iris_model",
        "algorithm": "RandomForestClassifier (scikit-learn)",
        "accuracy": run.data.metrics.get("accuracy"),
        "training_date": trained_at.isoformat(timespec="seconds"),
        "run_id": RUN_ID,
    }

    logger.info({
        "event": "startup",
        "run_id": RUN_ID,
        "model_uri": MODEL_URI,
        "accuracy": state["info"]["accuracy"],
    })
    yield
    state.clear()


app = FastAPI(title="API de inferencia Iris", version="1.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/model-info")
def model_info():
    return state["info"]


@app.post("/predict")
def predict(data: IrisInput):
    inicio = time.perf_counter()

    # Orden de feature_order del contrato (el modelo recibe valores por posición)
    features = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width,
    ]]
    species = int(state["model"].predict(features)[0])
    latency_ms = round((time.perf_counter() - inicio) * 1000, 2)

    logger.info({
        "event": "prediction",
        "input": data.model_dump(by_alias=True),
        "species": species,
        "species_name": SPECIES[species],
        "run_id": RUN_ID,
        "latency_ms": latency_ms,
    })

    return {
        "species": species,
        "species_name": SPECIES[species],
        "run_id": RUN_ID,
    }