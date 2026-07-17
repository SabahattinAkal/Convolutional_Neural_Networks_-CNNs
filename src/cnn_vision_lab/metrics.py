"""Dependency-light multiclass metrics and SVG confusion matrix rendering."""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np


def _column_label_lines(value: object) -> tuple[str, ...]:
    """Split compact compound labels so they fit above one matrix cell."""

    label = str(value)
    for separator in ("/", " "):
        if separator in label:
            first, second = label.split(separator, maxsplit=1)
            if first and second:
                return first, second
    return (label,)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    predicted = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if len(true) != len(predicted):
        raise ValueError("y_true and y_pred must contain the same number of items")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    if len(true) and (true.min() < 0 or predicted.min() < 0 or true.max() >= num_classes or predicted.max() >= num_classes):
        raise ValueError("labels must fall within the configured class range")
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (true, predicted), 1)
    return matrix


def classification_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_names: tuple[str, ...] | list[str],
) -> dict[str, object]:
    scores = np.asarray(probabilities, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] != len(class_names):
        raise ValueError("probabilities must have shape (samples, classes)")
    predicted = np.argmax(scores, axis=1)
    true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    matrix = confusion_matrix(true, predicted, len(class_names))
    per_class: dict[str, dict[str, float | int]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1_scores: list[float] = []
    for index, name in enumerate(class_names):
        true_positive = int(matrix[index, index])
        false_positive = int(matrix[:, index].sum() - true_positive)
        false_negative = int(matrix[index, :].sum() - true_positive)
        support = int(matrix[index, :].sum())
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        per_class[name] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": support,
        }
    return {
        "accuracy": round(float(np.mean(predicted == true)), 6) if len(true) else 0.0,
        "macro_precision": round(float(np.mean(precisions)), 6),
        "macro_recall": round(float(np.mean(recalls)), 6),
        "macro_f1": round(float(np.mean(f1_scores)), 6),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def render_confusion_matrix_svg(
    matrix: np.ndarray,
    class_names: tuple[str, ...] | list[str],
    destination: str | Path,
) -> Path:
    matrix = np.asarray(matrix)
    if matrix.shape != (len(class_names), len(class_names)):
        raise ValueError("matrix shape must match class_names")
    cell = 64
    margin_left = 150
    margin_top = 126
    width = margin_left + cell * len(class_names) + 24
    height = margin_top + cell * len(class_names) + 54
    maximum = max(1, int(matrix.max()))
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<style>text{font-family:system-ui,sans-serif;fill:#e2e8f0}.n{font-weight:700}.label{font-size:12px}.column-label{font-size:11px;font-weight:600}</style>',
        f'<text x="{width / 2}" y="30" text-anchor="middle" font-size="20" font-weight="700">Confusion matrix</text>',
        f'<text x="{margin_left + cell * len(class_names) / 2}" y="58" text-anchor="middle" font-size="14">Predicted label</text>',
        f'<text x="18" y="{margin_top + cell * len(class_names) / 2}" transform="rotate(-90 18 {margin_top + cell * len(class_names) / 2})" text-anchor="middle" font-size="14">True label</text>',
    ]
    for index, name in enumerate(class_names):
        safe = html.escape(str(name))
        x = margin_left + index * cell + cell / 2
        column_lines = tuple(html.escape(line) for line in _column_label_lines(name))
        if len(column_lines) == 1:
            pieces.append(
                f'<text class="column-label" x="{x}" y="{margin_top - 14}" text-anchor="middle">{column_lines[0]}</text>'
            )
        else:
            pieces.append(
                f'<text class="column-label" text-anchor="middle">'
                f'<tspan x="{x}" y="{margin_top - 27}">{column_lines[0]}</tspan>'
                f'<tspan x="{x}" dy="13">{column_lines[1]}</tspan>'
                '</text>'
            )
        y = margin_top + index * cell + cell / 2 + 4
        pieces.append(f'<text class="label" x="{margin_left - 10}" y="{y}" text-anchor="end">{safe}</text>')
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            value = int(matrix[row, column])
            intensity = value / maximum
            red = round(30 + 55 * intensity)
            green = round(41 + 75 * intensity)
            blue = round(59 + 170 * intensity)
            x = margin_left + column * cell
            y = margin_top + row * cell
            pieces.append(f'<rect x="{x}" y="{y}" width="{cell - 2}" height="{cell - 2}" rx="5" fill="rgb({red},{green},{blue})"/>')
            pieces.append(f'<text class="n" x="{x + cell / 2}" y="{y + cell / 2 + 5}" text-anchor="middle">{value}</text>')
    pieces.append("</svg>")
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(pieces), encoding="utf-8")
    return path
