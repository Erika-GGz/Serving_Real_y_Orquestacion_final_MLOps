# app.py - API de inferencia del modelo Iris (FastAPI + Pydantic)
import os
from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
RUN_ID = os.getenv("RUN_ID", "45ff13aae3f946aeb9a39af611883ce8")
MODEL_URI = os.getenv("MODEL_URI", f"runs:/{RUN_ID}/iris_model")

SPECIES = {0: "setosa", 1: "versicolor", 2: "virginica"}

state = {}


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
    # El modelo se carga una sola vez, al iniciar la API
    mlflow.set_tracking_uri(TRACKING_URI)
    state["model"] = mlflow.sklearn.load_model(MODEL_URI)
    yield
    state.clear()


app = FastAPI(title="API de inferencia Iris", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict")
def predict(data: IrisInput):
    # Orden de feature_order del contrato
    features = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width,
    ]]
    species = int(state["model"].predict(features)[0])
    return {
        "species": species,
        "species_name": SPECIES[species],
        "run_id": RUN_ID,
    }