"""Portable TensorFlow Lite export."""

from __future__ import annotations

from pathlib import Path
from typing import Literal


def export_tflite(model, destination: str | Path, *, quantization: Literal["float32", "dynamic"] = "dynamic") -> Path:
    import tensorflow as tf

    if quantization not in {"float32", "dynamic"}:
        raise ValueError("quantization must be 'float32' or 'dynamic'")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantization == "dynamic":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    payload = converter.convert()
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path
