from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Callable, Protocol

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.inference import FaceMaskPredictor, FacePrediction, InvalidImageError

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class Predictor(Protocol):
    def predict(self, image_bytes: bytes) -> list[FacePrediction]: ...


class FaceResponse(BaseModel):
    bounding_box: list[int]
    prediction: str
    score: float = Field(description="Maximum softmax score; not calibrated.")
    detection_score: float


class PredictionResponse(BaseModel):
    face_count: int
    faces: list[FaceResponse]


def create_app(
    predictor_factory: Callable[[], Predictor] | None = None,
) -> FastAPI:
    factory = predictor_factory or FaceMaskPredictor

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        app.state.predictor = factory()
        yield

    app = FastAPI(
        title="Facemask Detector API",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/predict", response_model=PredictionResponse)
    async def predict(file: UploadFile = File(...)) -> PredictionResponse:
        try:
            image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        finally:
            await file.close()

        if len(image_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Upload exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB limit.",
            )

        try:
            faces = await asyncio.to_thread(
                app.state.predictor.predict,
                image_bytes,
            )
        except InvalidImageError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        return PredictionResponse(face_count=len(faces), faces=faces)

    return app


app = create_app()
