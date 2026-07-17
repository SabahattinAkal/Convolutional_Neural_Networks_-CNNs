"""Training, evaluation, inspection, and prediction commands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .data import load_dataset
from .explain import make_gradcam_heatmap, overlay_heatmap
from .inference import load_and_prepare, top_predictions
from .metrics import classification_metrics, render_confusion_matrix_svg
from .models import build_custom_cnn, build_transfer_model, compile_model, set_global_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cnn-vision-lab", description="CNN training and explainable inference lab")
    subcommands = parser.add_subparsers(dest="command", required=True)

    train = subcommands.add_parser("train", help="train and evaluate a model")
    train.add_argument("--dataset", choices=["cifar10", "fashion_mnist"], default="cifar10")
    train.add_argument("--model", choices=["custom", "transfer"], default="custom")
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--train-limit", type=int)
    train.add_argument("--test-limit", type=int)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--transfer-weights", choices=["imagenet", "none"], default="imagenet")
    train.add_argument("--output", type=Path, default=Path("artifacts"))

    predict = subcommands.add_parser("predict", help="classify one image with a saved model")
    predict.add_argument("image", type=Path)
    predict.add_argument("--model-path", type=Path, default=Path("artifacts/model.keras"))
    predict.add_argument("--metadata", type=Path, default=Path("artifacts/metadata.json"))
    predict.add_argument("--top-k", type=int, default=3)
    predict.add_argument("--gradcam", type=Path, default=Path("artifacts/gradcam.png"))

    inspect = subcommands.add_parser("inspect", help="inspect an image tensor without training")
    inspect.add_argument("image", type=Path)
    return parser


def _train(args: argparse.Namespace) -> int:
    import tensorflow as tf

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    set_global_seed(args.seed)
    bundle = load_dataset(
        args.dataset,
        seed=args.seed,
        train_limit=args.train_limit,
        test_limit=args.test_limit,
    )
    if args.model == "custom":
        model = build_custom_cnn(bundle.input_shape, len(bundle.class_names))
    else:
        weights = None if args.transfer_weights == "none" else "imagenet"
        model = build_transfer_model(bundle.input_shape, len(bundle.class_names), weights=weights)
    compile_model(model, learning_rate=args.learning_rate)
    args.output.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(args.output / "best.keras", monitor="val_loss", save_best_only=True),
    ]
    history = model.fit(
        bundle.train_images,
        bundle.train_labels,
        validation_data=(bundle.validation_images, bundle.validation_labels),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    probabilities = model.predict(bundle.test_images, batch_size=args.batch_size, verbose=0)
    metrics = classification_metrics(bundle.test_labels, probabilities, bundle.class_names)
    model.save(args.output / "model.keras")
    (args.output / "history.json").write_text(
        json.dumps({key: [round(float(value), 8) for value in values] for key, values in history.history.items()}, indent=2),
        encoding="utf-8",
    )
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    metadata = {
        "dataset": args.dataset,
        "model_type": args.model,
        "class_names": list(bundle.class_names),
        "input_shape": list(bundle.input_shape),
        "seed": args.seed,
        "tensorflow_version": tf.__version__,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    render_confusion_matrix_svg(np.asarray(metrics["confusion_matrix"]), bundle.class_names, args.output / "confusion_matrix.svg")
    print(json.dumps({"artifacts": str(args.output), **{key: metrics[key] for key in ("accuracy", "macro_f1")}}, indent=2))
    return 0


def _predict(args: argparse.Namespace) -> int:
    import tensorflow as tf

    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    class_names = metadata["class_names"]
    model = tf.keras.models.load_model(args.model_path)
    original, batch = load_and_prepare(args.image, model)
    probabilities = model.predict(batch, verbose=0)[0]
    heatmap, predicted_index = make_gradcam_heatmap(model, batch)
    overlay_heatmap(original, heatmap, args.gradcam)
    report = {
        "predicted_class": class_names[predicted_index],
        "top_predictions": top_predictions(probabilities, class_names, args.top_k),
        "gradcam": str(args.gradcam),
    }
    print(json.dumps(report, indent=2))
    return 0


def _inspect(args: argparse.Namespace) -> int:
    with Image.open(args.image) as image:
        array = np.asarray(image)
        report = {"path": str(args.image), "mode": image.mode, "width": image.width, "height": image.height, "tensor_shape": list(array.shape)}
    print(json.dumps(report, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        return _train(args)
    if args.command == "predict":
        return _predict(args)
    return _inspect(args)
