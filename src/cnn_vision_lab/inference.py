"""Image preparation and top-k inference helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def prepare_image(image: Image.Image, model) -> np.ndarray:
    input_shape = tuple(model.input_shape)
    if len(input_shape) != 4 or input_shape[1] is None or input_shape[2] is None:
        raise ValueError("model must have a fixed channels-last image input")
    height, width, channels = (int(value) for value in input_shape[1:])
    mode = "RGB" if channels == 3 else "L"
    fitted = ImageOps.fit(image.convert(mode), (width, height), method=Image.Resampling.LANCZOS)
    array = np.asarray(fitted, dtype=np.uint8)
    if channels == 1:
        array = array[..., None]
    return array[None, ...]


def load_and_prepare(path: str | Path, model) -> tuple[Image.Image, np.ndarray]:
    with Image.open(path) as loaded:
        original = loaded.convert("RGB")
    return original, prepare_image(original, model)


def top_predictions(probabilities: np.ndarray, class_names: list[str] | tuple[str, ...], top_k: int = 3) -> list[dict[str, object]]:
    scores = np.asarray(probabilities, dtype=float).reshape(-1)
    if len(scores) != len(class_names):
        raise ValueError("class name count does not match prediction width")
    top_k = min(max(1, top_k), len(class_names))
    indices = np.argsort(-scores)[:top_k]
    return [
        {"class_index": int(index), "label": class_names[index], "probability": round(float(scores[index]), 6)}
        for index in indices
    ]
