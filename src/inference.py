from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import TypedDict

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision.models import mobilenet_v2
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

IMAGE_SIZE = 224
MAX_IMAGE_PIXELS = 20_000_000
DET_SCORE_THRESHOLD = 0.7
DET_NMS_THRESHOLD = 0.3
DET_MAX_SIDE = 960
MIN_FACE_SIZE = 40
CROP_MARGIN = 0.10


class InvalidImageError(ValueError):
    """Raised when the supplied bytes are not a supported, bounded image."""


class FacePrediction(TypedDict):
    bounding_box: list[int]
    prediction: str
    score: float
    detection_score: float


class FaceMaskPredictor:
    def __init__(self, device: torch.device | None = None) -> None:
        root_dir = Path(__file__).resolve().parents[1]
        model_dir = root_dir / "models"
        model_path = model_dir / "mobilenetv2_full_dataset.pth"
        metadata_path = model_dir / "full_dataset_metadata.json"
        detector_path = model_dir / "face_detection_yunet_2023mar.onnx"

        missing_assets = [
            path for path in (model_path, metadata_path, detector_path)
            if not path.is_file()
        ]
        if missing_assets:
            missing = ", ".join(str(path) for path in missing_assets)
            raise FileNotFoundError(f"Required inference assets are missing: {missing}")

        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        self.class_names: list[str] = metadata["dataset"]["classes"]
        if len(self.class_names) != 2:
            raise ValueError(
                f"Expected a binary classifier, got classes: {self.class_names}"
            )

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.preprocess = Compose([
            Resize((IMAGE_SIZE, IMAGE_SIZE)),
            ToTensor(),
            Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self.model = mobilenet_v2(weights=None)
        self.model.classifier = nn.Sequential(
            nn.Linear(self.model.last_channel, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2),
        )
        state_dict = torch.load(
            model_path,
            map_location=self.device,
            weights_only=True,
        )
        self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device).eval()

        self.face_detector = cv2.FaceDetectorYN.create(
            str(detector_path),
            "",
            (320, 320),
            DET_SCORE_THRESHOLD,
            DET_NMS_THRESHOLD,
            5000,
        )
        self._inference_lock = Lock()

    def predict(self, image_bytes: bytes) -> list[FacePrediction]:
        if not image_bytes:
            raise InvalidImageError("The uploaded image is empty.")

        try:
            with Image.open(BytesIO(image_bytes)) as image:
                width, height = image.size
                if width <= 0 or height <= 0:
                    raise InvalidImageError("The uploaded image has invalid dimensions.")
                if width * height > MAX_IMAGE_PIXELS:
                    raise InvalidImageError(
                        f"Image exceeds the {MAX_IMAGE_PIXELS:,}-pixel limit."
                    )
                image_rgb = np.asarray(image.convert("RGB"))
        except InvalidImageError:
            raise
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
            raise InvalidImageError(
                "The upload is not a supported or readable image."
            ) from error

        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        with self._inference_lock:
            return self._predict_bgr(image_bgr)

    def _predict_bgr(self, image_bgr: np.ndarray) -> list[FacePrediction]:
        height, width = image_bgr.shape[:2]
        scale = min(1.0, DET_MAX_SIDE / max(height, width))
        resized = (
            cv2.resize(
                image_bgr,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
            if scale < 1.0
            else image_bgr
        )

        scale_x = resized.shape[1] / width
        scale_y = resized.shape[0] / height
        self.face_detector.setInputSize((resized.shape[1], resized.shape[0]))
        _, detections = self.face_detector.detect(resized)
        boxes: list[tuple[int, int, int, int, float]] = []

        if detections is not None:
            for detection in detections:
                x, y, box_width, box_height = detection[:4]
                x1 = max(int(x / scale_x), 0)
                y1 = max(int(y / scale_y), 0)
                x2 = min(int((x + box_width) / scale_x), width)
                y2 = min(int((y + box_height) / scale_y), height)

                if min(x2 - x1, y2 - y1) >= MIN_FACE_SIZE:
                    boxes.append((
                        x1,
                        y1,
                        x2 - x1,
                        y2 - y1,
                        float(detection[-1]),
                    ))

        if not boxes:
            return []

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        crops = []
        for x, y, box_width, box_height, _ in boxes:
            pad_x = int(box_width * CROP_MARGIN)
            pad_y = int(box_height * CROP_MARGIN)
            x1 = max(x - pad_x, 0)
            y1 = max(y - pad_y, 0)
            x2 = min(x + box_width + pad_x, width)
            y2 = min(y + box_height + pad_y, height)
            crop = Image.fromarray(image_rgb[y1:y2, x1:x2])
            crops.append(self.preprocess(crop))

        batch = torch.stack(crops).to(self.device, non_blocking=True)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(batch), dim=1).cpu()

        scores, class_indices = probabilities.max(dim=1)
        return [
            {
                "bounding_box": [x, y, box_width, box_height],
                "prediction": self.class_names[class_index],
                "score": float(score),
                "detection_score": detection_score,
            }
            for (x, y, box_width, box_height, detection_score), score, class_index
            in zip(boxes, scores.tolist(), class_indices.tolist())
        ]
