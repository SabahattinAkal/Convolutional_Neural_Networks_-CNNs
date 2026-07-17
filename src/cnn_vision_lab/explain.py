"""Grad-CAM generation and visual overlays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def find_last_feature_layer(model) -> str:
    """Return the last top-level layer producing a spatial feature map."""

    for layer in reversed(model.layers):
        if layer.__class__.__name__ == "Conv2D":
            return layer.name
    for layer in reversed(model.layers):
        try:
            shape = tuple(layer.output.shape)
        except (AttributeError, TypeError):
            continue
        if len(shape) == 4:
            return layer.name
    raise ValueError("model does not expose a four-dimensional feature layer")


def make_gradcam_heatmap(model, image_batch: np.ndarray, class_index: int | None = None) -> tuple[np.ndarray, int]:
    import tensorflow as tf

    layer_name = find_last_feature_layer(model)
    target_layer = model.get_layer(layer_name)
    gradient_model = tf.keras.Model(model.inputs, [target_layer.output, model.output])
    tensor = tf.convert_to_tensor(image_batch)
    with tf.GradientTape() as tape:
        feature_maps, predictions = gradient_model(tensor, training=False)
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        target_score = predictions[:, class_index]
    gradients = tape.gradient(target_score, feature_maps)
    if gradients is None:
        raise RuntimeError("could not compute gradients for the selected feature layer")
    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(feature_maps[0] * weights, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    maximum = tf.reduce_max(heatmap)
    heatmap = tf.where(maximum > 0, heatmap / maximum, heatmap)
    return heatmap.numpy(), int(class_index)


def overlay_heatmap(
    original: Image.Image,
    heatmap: np.ndarray,
    destination: str | Path | None = None,
    *,
    alpha: float = 0.45,
) -> Image.Image:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    base = original.convert("RGB")
    normalized = np.clip(heatmap, 0, 1)
    red = np.full_like(normalized, 255, dtype=np.uint8)
    green = np.asarray(normalized * 255, dtype=np.uint8)
    blue = np.zeros_like(red)
    colored = np.stack((red, green, blue), axis=-1)
    layer = Image.fromarray(colored, mode="RGB").resize(base.size, Image.Resampling.BILINEAR)
    overlay = Image.blend(base, layer, alpha)
    if destination is not None:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        overlay.save(path)
    return overlay
