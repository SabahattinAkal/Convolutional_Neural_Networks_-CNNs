"""Built-in image datasets and reproducible train/validation/test splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
FASHION_MNIST_CLASSES = (
    "t-shirt/top",
    "trouser",
    "pullover",
    "dress",
    "coat",
    "sandal",
    "shirt",
    "sneaker",
    "bag",
    "ankle boot",
)


@dataclass(frozen=True)
class DatasetBundle:
    train_images: np.ndarray
    train_labels: np.ndarray
    validation_images: np.ndarray
    validation_labels: np.ndarray
    test_images: np.ndarray
    test_labels: np.ndarray
    class_names: tuple[str, ...]

    @property
    def input_shape(self) -> tuple[int, int, int]:
        return tuple(int(value) for value in self.train_images.shape[1:])


def _limit_balanced(
    images: np.ndarray,
    labels: np.ndarray,
    limit: int | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if limit is None or limit >= len(images):
        return images, labels
    if limit < 10:
        raise ValueError("dataset limit must be at least 10")
    selected: list[int] = []
    classes = np.unique(labels)
    per_class = max(1, limit // len(classes))
    for class_id in classes:
        candidates = np.flatnonzero(labels == class_id)
        selected.extend(rng.choice(candidates, size=min(per_class, len(candidates)), replace=False).tolist())
    remaining = limit - len(selected)
    if remaining > 0:
        pool = np.setdiff1d(np.arange(len(images)), np.asarray(selected), assume_unique=False)
        selected.extend(rng.choice(pool, size=remaining, replace=False).tolist())
    indices = np.asarray(selected[:limit])
    rng.shuffle(indices)
    return images[indices], labels[indices]


def load_dataset(
    name: Literal["cifar10", "fashion_mnist"] = "cifar10",
    *,
    validation_fraction: float = 0.15,
    seed: int = 42,
    train_limit: int | None = None,
    test_limit: int | None = None,
) -> DatasetBundle:
    """Download a Keras dataset and create a leak-free validation split."""

    if not 0.05 <= validation_fraction <= 0.4:
        raise ValueError("validation_fraction must be between 0.05 and 0.4")
    import tensorflow as tf

    if name == "cifar10":
        (train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.cifar10.load_data()
        class_names = CIFAR10_CLASSES
    elif name == "fashion_mnist":
        (train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.fashion_mnist.load_data()
        train_images = np.repeat(train_images[..., None], 3, axis=-1)
        test_images = np.repeat(test_images[..., None], 3, axis=-1)
        class_names = FASHION_MNIST_CLASSES
    else:
        raise ValueError(f"unsupported dataset: {name}")

    train_labels = np.asarray(train_labels).reshape(-1).astype(np.int64)
    test_labels = np.asarray(test_labels).reshape(-1).astype(np.int64)
    rng = np.random.default_rng(seed)
    train_images, train_labels = _limit_balanced(train_images, train_labels, train_limit, rng)
    test_images, test_labels = _limit_balanced(test_images, test_labels, test_limit, rng)

    indices = rng.permutation(len(train_images))
    validation_size = max(1, round(len(indices) * validation_fraction))
    validation_indices = indices[:validation_size]
    train_indices = indices[validation_size:]
    return DatasetBundle(
        train_images=np.asarray(train_images[train_indices]),
        train_labels=train_labels[train_indices],
        validation_images=np.asarray(train_images[validation_indices]),
        validation_labels=train_labels[validation_indices],
        test_images=np.asarray(test_images),
        test_labels=test_labels,
        class_names=class_names,
    )
