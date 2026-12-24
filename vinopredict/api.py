"""Validated FastAPI inference for a locally trained, trusted model."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from .schema import FEATURES, LABELS, SCHEMA_VERSION, Prediction, WineFeatures


def load_artifact(path: Path) -> dict | None:
    if not path.is_file():
        return None
    # joblib uses pickle internally. Load only artifacts produced by this
    # training script in a trusted local environment, never user uploads.
    artifact = joblib.load(path)
    if (
        not isinstance(artifact, dict)
        or artifact.get("schema_version") != SCHEMA_VERSION
        or artifact.get("features") != list(FEATURES)
        or set(artifact.get("labels", [])) != set(LABELS)
        or not isinstance(artifact.get("model_name"), str)
        or not hasattr(artifact.get("pipeline"), "predict_proba")
        or set(artifact["pipeline"].classes_) != set(LABELS)
    ):
        raise ValueError("Incompatible model artifact. Train a new model using vinopredict.train.")
    return artifact


def create_app(model_path: str | Path | None = None) -> FastAPI:
    path = Path(model_path or os.environ.get("MODEL_PATH", "artifacts/model.joblib"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.artifact = load_artifact(path)
        yield

    app = FastAPI(
        title="VinoPredict",
        description="Educational wine quality classification API. Not a safety or regulatory assessment.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request) -> dict:
        artifact = request.app.state.artifact
        if artifact is None:
            raise HTTPException(status_code=503, detail="Model not loaded; train a model first.")
        return {"status": "ready", "model_name": artifact["model_name"]}

    @app.post("/predict", response_model=Prediction)
    def predict(features: WineFeatures, request: Request) -> Prediction:
        artifact = request.app.state.artifact
        if artifact is None:
            raise HTTPException(status_code=503, detail="Model not loaded; train a model first.")
        row = pd.DataFrame([features.model_dump()], columns=list(FEATURES))
        pipeline = artifact["pipeline"]
        probabilities = pipeline.predict_proba(row)[0]
        if not np.isfinite(probabilities).all():
            raise HTTPException(status_code=500, detail="Model produced invalid probabilities.")
        return Prediction(
            predicted_quality=str(pipeline.predict(row)[0]),
            class_probabilities={str(label): float(prob) for label, prob in zip(pipeline.classes_, probabilities)},
            model_name=artifact["model_name"],
        )

    return app


app = create_app()
