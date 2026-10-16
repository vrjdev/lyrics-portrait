"""Face detection: YuNet (2023-mar) first, Haar cascades (incl. profiles) as fallback."""

from __future__ import annotations

import os
import threading
import urllib.request
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

YUNET_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "face_detection_yunet_2023mar.onnx")
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
_CASCADES: dict[str, cv2.CascadeClassifier] = {}
_YUNET: cv2.FaceDetectorYN | None = None
_YUNET_LOCK = threading.Lock()


def _yunet() -> cv2.FaceDetectorYN:
    """YuNet (2023-mar) is the primary detector; fetched once if missing."""
    global _YUNET
    if _YUNET is None:
        path = os.path.abspath(YUNET_PATH)
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            urllib.request.urlretrieve(YUNET_URL, path)
        _YUNET = cv2.FaceDetectorYN.create(path, "", (320, 320), 0.6, 0.3, 5000)
    return _YUNET


def _cascade(name: str) -> cv2.CascadeClassifier:
    if name not in _CASCADES:
        clf = cv2.CascadeClassifier(cv2.data.haarcascades + name)
        if clf.empty():
            raise RuntimeError(f"could not load OpenCV cascade {name}")
        _CASCADES[name] = clf
    return _CASCADES[name]


@dataclass
class Face:
    """Face box as fractions of image width/height (x, y, w, h)."""

    x: float
    y: float
    w: float
    h: float
    kind: str = "yunet"  # yunet | frontal | profile | manual

    def as_list(self) -> list[float]:
        return [round(v, 4) for v in (self.x, self.y, self.w, self.h)]


def _detect_yunet(img: Image.Image) -> Face | None:
    scale = 1280 / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    bgr = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    H, W = bgr.shape[:2]
    with _YUNET_LOCK:
        det = _yunet()
        det.setInputSize((W, H))
        _, faces = det.detect(bgr)
    if faces is None or len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])[:4]
    x, y = max(0.0, float(x)), max(0.0, float(y))
    return Face(x / W, y / H, min(float(w), W - x) / W, min(float(h), H - y) / H, "yunet")


def detect_face(img: Image.Image) -> Face | None:
    """Largest face: YuNet first, then Haar cascades (which also cover profiles)."""
    img = ImageOps.exif_transpose(img)
    face = _detect_yunet(img)
    if face is not None:
        return face
    return _detect_haar(img)


def _detect_haar(img: Image.Image) -> Face | None:
    img = img.convert("L")
    scale = 800 / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    gray = cv2.equalizeHist(np.asarray(img))
    H, W = gray.shape
    min_size = (max(24, W // 14), max(24, W // 14))

    def run(name: str, image: np.ndarray, neighbors: int, flip: bool = False):
        boxes = _cascade(name).detectMultiScale(
            image, scaleFactor=1.08, minNeighbors=neighbors, minSize=min_size
        )
        out = []
        for x, y, w, h in boxes:
            if flip:
                x = W - x - w
            out.append((int(x), int(y), int(w), int(h)))
        return out

    flipped = cv2.flip(gray, 1)
    attempts = [
        ("frontal", lambda: run("haarcascade_frontalface_default.xml", gray, 5)),
        ("frontal", lambda: run("haarcascade_frontalface_alt2.xml", gray, 4)),
        ("profile", lambda: run("haarcascade_profileface.xml", gray, 4)
                            + run("haarcascade_profileface.xml", flipped, 4, flip=True)),
    ]
    for kind, find in attempts:
        boxes = find()
        if boxes:
            x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
            return Face(x / W, y / H, w / W, h / H, kind)
    return None

