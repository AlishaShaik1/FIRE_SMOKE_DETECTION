import ast
import base64
from io import BytesIO
from math import ceil
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


class InvalidImage(ValueError):
    pass


class ModelUnavailable(RuntimeError):
    pass


def decode_image(data: bytes) -> np.ndarray:
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise InvalidImage("Use a JPEG, PNG or WebP image.")
            if image.width * image.height > 12_000_000:
                raise InvalidImage("Images must contain at most 12 megapixels.")
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise InvalidImage("The image could not be decoded.") from error
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class _OnnxModel:
    """Lightweight CPU inference wrapper for exported YOLOv8 ONNX weights."""

    def __init__(self, weights: Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        raw_names = self.session.get_modelmeta().custom_metadata_map.get("names", "")
        try:
            parsed = ast.literal_eval(raw_names) if raw_names else {}
        except (ValueError, SyntaxError):
            parsed = {}
        if not isinstance(parsed, dict) or {str(v).strip().lower() for v in parsed.values()} != {"fire", "smoke"}:
            raise ModelUnavailable("The checkpoint must contain the fire and smoke classes.")
        self.names = {int(k): str(v).strip().lower() for k, v in parsed.items()}

    def predict(self, frame: np.ndarray, confidence: float) -> list[dict]:
        height, width = frame.shape[:2]
        scale = min(640 / height, 640 / width)
        new_w, new_h = round(width * scale), round(height * scale)
        dw, dh = (640 - new_w) / 2, (640 - new_h) / 2
        top, bottom = round(dh - 0.1), round(dh + 0.1)
        left, right = round(dw - 0.1), round(dw + 0.1)

        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        blob = (
            np.ascontiguousarray(cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))[None]
            .astype(np.float32) / 255.0
        )

        preds = self.session.run(None, {self.input_name: blob})[0][0].T
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(preds)), class_ids]
        mask = scores >= confidence
        if not np.any(mask):
            return []

        preds, class_ids, scores = preds[mask], class_ids[mask], scores[mask]
        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = np.clip((cx - bw / 2 - left) / scale, 0, width)
        y1 = np.clip((cy - bh / 2 - top) / scale, 0, height)
        x2 = np.clip((cx + bw / 2 - left) / scale, 0, width)
        y2 = np.clip((cy + bh / 2 - top) / scale, 0, height)

        detections = []
        for cid in np.unique(class_ids):
            idx = np.where(class_ids == cid)[0]
            boxes_xywh = [
                [float(x1[i]), float(y1[i]), float(x2[i] - x1[i]), float(y2[i] - y1[i])]
                for i in idx
            ]
            score_list = [float(scores[i]) for i in idx]
            for keep in cv2.dnn.NMSBoxes(boxes_xywh, score_list, confidence, 0.7):
                i = idx[int(keep)]
                detections.append({
                    "label": self.names[int(cid)],
                    "confidence": round(float(scores[i]), 4),
                    "box": [round(float(x1[i])), round(float(y1[i])), round(float(x2[i])), round(float(y2[i]))],
                })
        return sorted(detections, key=lambda item: item["confidence"], reverse=True)


class Detector:
    def __init__(self, weights: Path, device: str | None = None):
        self.weights = weights
        self.device = device
        self._model = None
        self._backend = None
        self._lock = Lock()

    def available(self) -> bool:
        if self.weights.is_file():
            return True
        return self.weights.suffix.lower() == ".pt" and self.weights.with_suffix(".onnx").is_file()

    def _load_model(self):
        target = self.weights
        if target.suffix.lower() == ".onnx":
            if not target.is_file():
                raise ModelUnavailable("Model weights are missing. Place your trained best.pt in backend/weights or set FIRE_MODEL_PATH.")
            self._backend = "onnx"
            return _OnnxModel(target)

        onnx_sibling = target.with_suffix(".onnx")
        try:
            from ultralytics import YOLO
        except ImportError:
            if onnx_sibling.is_file():
                self._backend = "onnx"
                return _OnnxModel(onnx_sibling)
            raise ModelUnavailable("Model weights are missing. Place your trained best.pt in backend/weights or set FIRE_MODEL_PATH.")

        if not target.is_file():
            if onnx_sibling.is_file():
                self._backend = "onnx"
                return _OnnxModel(onnx_sibling)
            raise ModelUnavailable("Model weights are missing. Place your trained best.pt in backend/weights or set FIRE_MODEL_PATH.")

        model = YOLO(str(target), task="detect")
        if {name.strip().lower() for name in model.names.values()} != {"fire", "smoke"}:
            raise ModelUnavailable("The checkpoint must contain the fire and smoke classes.")
        self._backend = "ultralytics"
        return model

    def predict(self, frame: np.ndarray, confidence: float) -> list[dict]:
        with self._lock:
            if self._model is None:
                self._model = self._load_model()
            if self._backend == "onnx":
                return self._model.predict(frame, confidence)
            result = self._model.predict(
                frame, conf=confidence, imgsz=640, device=self.device, verbose=False,
            )[0]
            boxes = result.boxes.data.cpu().tolist()
        return [
            {
                "label": result.names[int(class_id)].strip().lower(),
                "confidence": round(score, 4),
                "box": [round(x1), round(y1), round(x2), round(y2)],
            }
            for x1, y1, x2, y2, score, class_id in boxes
        ]


def annotate(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    output = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    colors = {"fire": (35, 80, 245), "smoke": (85, 91, 103)}
    height, width = frame.shape[:2]
    for detection in detections:
        left, top, right, bottom = detection["box"]
        color = colors[detection["label"]]
        cv2.rectangle(output, (left, top), (right, bottom), color, 2)
        caption = f'{detection["label"]} {detection["confidence"]:.0%}'
        (caption_width, caption_height), _ = cv2.getTextSize(caption, font, 0.5, 1)
        label_x = max(0, min(left, width - caption_width - 8))
        label_y = min(height - 3, max(caption_height + 5, top - 3))
        cv2.rectangle(output, (label_x, label_y - caption_height - 5),
                      (label_x + caption_width + 8, label_y + 3), color, cv2.FILLED)
        cv2.putText(output, caption, (label_x + 4, label_y - 1),
                    font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return output


def detect_image(detector: Detector, data: bytes, confidence: float) -> dict:
    return detect_frame(detector, decode_image(data), confidence)


def detect_image_with_crops(detector: Detector, data: bytes, confidence: float) -> dict:
    frame = decode_image(data)
    detections = detector.predict(frame, confidence)
    if not detections:
        detections = predict_image_crops(detector, frame, confidence)
    return annotated_result(frame, detections)


def predict_image_crops(detector: Detector, frame: np.ndarray, confidence: float) -> list[dict]:
    height, width = frame.shape[:2]
    crop_w, crop_h = ceil(width * 0.65), ceil(height * 0.65)
    right, bottom = width - crop_w, height - crop_h
    if not right or not bottom:
        return []

    candidates = {"fire": [], "smoke": []}
    for y in sorted({0, bottom // 2, bottom}):
        for x in sorted({0, right // 2, right}):
            crop = frame[y:y + crop_h, x:x + crop_w]
            for detection in detector.predict(crop, confidence):
                left, top, x2, y2 = detection["box"]
                candidates[detection["label"]].append(
                    {**detection, "box": [left + x, top + y, x2 + x, y2 + y]}
                )

    detections = []
    for group in candidates.values():
        boxes = []
        for item in group:
            x1, y1, x2, y2 = item["box"]
            boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores = [item["confidence"] for item in group]
        indices = cv2.dnn.NMSBoxes(boxes, scores, 0.0, 0.45)
        detections.extend(group[index] for index in indices)
    return sorted(detections, key=lambda item: item["confidence"], reverse=True)


def detect_frame(detector: Detector, frame: np.ndarray, confidence: float) -> dict:
    return annotated_result(frame, detector.predict(frame, confidence))


def annotated_result(frame: np.ndarray, detections: list[dict]) -> dict:
    success, jpeg = cv2.imencode(".jpg", annotate(frame, detections), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not success:
        raise RuntimeError("Could not encode the annotated image.")
    height, width = frame.shape[:2]
    return {
        "width": width,
        "height": height,
        "detections": detections,
        "annotated_image": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
    }
