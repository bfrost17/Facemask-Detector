from collections.abc import Callable

from fastapi.testclient import TestClient

from src.api import Predictor, create_app
from src.inference import FacePrediction, InvalidImageError


class StubPredictor:
    def __init__(
        self,
        predictions: list[FacePrediction] | None = None,
        error: InvalidImageError | None = None,
    ) -> None:
        self.predictions = predictions or []
        self.error = error
        self.received_bytes: bytes | None = None

    def predict(self, image_bytes: bytes) -> list[FacePrediction]:
        self.received_bytes = image_bytes
        if self.error is not None:
            raise self.error
        return self.predictions


def make_client(predictor: Predictor) -> TestClient:
    factory: Callable[[], Predictor] = lambda: predictor
    return TestClient(create_app(predictor_factory=factory))


def test_health_endpoint() -> None:
    with make_client(StubPredictor()) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_face_results() -> None:
    predictor = StubPredictor(predictions=[{
        "bounding_box": [12, 24, 80, 100],
        "prediction": "with_mask",
        "score": 0.98,
        "detection_score": 0.87,
    }])
    with make_client(predictor) as client:
        response = client.post(
            "/predict",
            files={"file": ("image.png", b"image bytes", "image/png")},
        )

    assert response.status_code == 200
    assert response.json() == {
        "face_count": 1,
        "faces": predictor.predictions,
    }
    assert predictor.received_bytes == b"image bytes"


def test_predict_returns_empty_faces_when_none_detected() -> None:
    with make_client(StubPredictor()) as client:
        response = client.post(
            "/predict",
            files={"file": ("image.png", b"image bytes", "image/png")},
        )

    assert response.status_code == 200
    assert response.json() == {"face_count": 0, "faces": []}


def test_predict_rejects_invalid_image() -> None:
    predictor = StubPredictor(error=InvalidImageError("Invalid image."))
    with make_client(predictor) as client:
        response = client.post(
            "/predict",
            files={"file": ("image.png", b"bad bytes", "image/png")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image."


def test_predict_rejects_oversized_upload(monkeypatch) -> None:
    import src.api as api

    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 4)
    with make_client(StubPredictor()) as client:
        response = client.post(
            "/predict",
            files={"file": ("image.png", b"12345", "image/png")},
        )

    assert response.status_code == 413
