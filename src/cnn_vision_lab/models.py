"""Custom CNN and transfer-learning model factories."""

from __future__ import annotations

from typing import Literal


def set_global_seed(seed: int) -> None:
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        pass


def build_custom_cnn(input_shape: tuple[int, int, int], num_classes: int):
    import tensorflow as tf

    inputs = tf.keras.Input(shape=input_shape, name="image")
    x = tf.keras.layers.Rescaling(1.0 / 255, name="normalize")(inputs)
    x = tf.keras.layers.RandomFlip("horizontal", name="augment_flip")(x)
    x = tf.keras.layers.RandomRotation(0.03, name="augment_rotation")(x)
    for index, filters in enumerate((32, 64, 128), start=1):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu", name=f"conv_{index}_a")(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu", name=f"conv_{index}_b")(x)
        x = tf.keras.layers.MaxPooling2D(name=f"pool_{index}")(x)
        x = tf.keras.layers.Dropout(0.10, name=f"block_dropout_{index}")(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = tf.keras.layers.Dense(96, activation="relu", name="dense_features")(x)
    x = tf.keras.layers.Dropout(0.35, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="custom_cnn")


def build_transfer_model(
    input_shape: tuple[int, int, int],
    num_classes: int,
    *,
    weights: Literal["imagenet"] | None = "imagenet",
):
    import tensorflow as tf

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(96, 96, 3),
        include_top=False,
        weights=weights,
    )
    backbone.trainable = False
    inputs = tf.keras.Input(shape=input_shape, name="image")
    x = tf.keras.layers.Resizing(96, 96, name="resize_for_backbone")(inputs)
    x = tf.keras.layers.RandomFlip("horizontal", name="augment_flip")(x)
    x = tf.keras.layers.Lambda(tf.keras.applications.mobilenet_v2.preprocess_input, name="preprocess")(x)
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = tf.keras.layers.Dropout(0.30, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="mobilenetv2_transfer")


def compile_model(model, *, learning_rate: float = 1e-3):
    import tensorflow as tf

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def unfreeze_transfer_backbone(model, *, last_layers: int = 20) -> int:
    """Unfreeze the final non-BatchNorm layers of a nested transfer backbone."""

    import tensorflow as tf

    if last_layers < 1:
        raise ValueError("last_layers must be positive")
    backbones = [layer for layer in model.layers if isinstance(layer, tf.keras.Model)]
    if not backbones:
        raise ValueError("model does not contain a nested transfer-learning backbone")
    backbone = backbones[-1]
    backbone.trainable = True
    for layer in backbone.layers:
        layer.trainable = False
    trainable = 0
    for layer in reversed(backbone.layers):
        if trainable >= last_layers:
            break
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            continue
        layer.trainable = True
        trainable += 1
    return trainable
