"""Loads the ONNX model and turns an image into a prediction.

Preprocessing matches training exactly:
    RGB -> resize 128x128 (bilinear) -> grayscale (0-255) -> shape (1,128,128,1)
"""
import io
import json
import os

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

IMG_SIZE = (128, 128)
GRAY_WEIGHTS = np.array([0.2989, 0.5870, 0.1140], dtype="float32")  # same as tf.image.rgb_to_grayscale


class ModelError(RuntimeError):
    """The model or class list is missing or does not match."""


class BadImage(ValueError):
    """The uploaded bytes are not a readable image."""


class Predictor:
    def __init__(self, model_path: str, classes_path: str):
        if not os.path.isfile(model_path):
            raise ModelError(
                f"Model file not found: {model_path}. Put blood_resnet.onnx next to app.py."
            )
        if not os.path.isfile(classes_path):
            raise ModelError(
                f"Class list not found: {classes_path}. Put class_names.json next to app.py."
            )
        with open(classes_path, encoding="utf-8") as f:
            self.classes = json.load(f)

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

        out_dim = self.session.get_outputs()[0].shape[-1]
        if isinstance(out_dim, int) and out_dim != len(self.classes):
            raise ModelError(
                f"Model outputs {out_dim} classes but class_names.json has {len(self.classes)}."
            )

    def preprocess(self, data: bytes, invert: bool = False) -> np.ndarray:
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise BadImage("That file is not a readable image.") from exc
        img = img.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
        gray = np.asarray(img, dtype="float32") @ GRAY_WEIGHTS
        if invert:
            gray = 255.0 - gray
        return gray[None, :, :, None]

    def predict(self, data: bytes, invert: bool = False, top_k: int = 3):
        x = self.preprocess(data, invert=invert)
        probs = self.session.run(None, {self.input_name: x})[0][0]
        order = np.argsort(probs)[::-1][:top_k]
        return [
            {"label": self.classes[i], "probability": round(float(probs[i]) * 100, 1)}
            for i in order
        ]
