"""Post-hoc probability calibration and reliability metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def _validate_probabilities(probabilities: np.ndarray) -> np.ndarray:
    scores = np.asarray(probabilities, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] < 2:
        raise ValueError("probabilities must have shape (samples, classes)")
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("probabilities must be finite and non-negative")
    row_sums = scores.sum(axis=1, keepdims=True)
    if (row_sums <= 0).any():
        raise ValueError("each probability row must have positive mass")
    return scores / row_sums


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scores = _validate_probabilities(probabilities)
    logits = np.log(np.clip(scores, 1e-12, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    exponentiated = np.exp(logits)
    return exponentiated / exponentiated.sum(axis=1, keepdims=True)


def negative_log_likelihood(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    scores = _validate_probabilities(probabilities)
    labels = np.asarray(y_true, dtype=np.int64).reshape(-1)
    if len(labels) != len(scores):
        raise ValueError("labels and probabilities must have equal sample counts")
    selected = scores[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(np.clip(selected, 1e-12, 1.0))))


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, bins: int = 15) -> float:
    if bins < 2:
        raise ValueError("bins must be at least 2")
    scores = _validate_probabilities(probabilities)
    labels = np.asarray(y_true, dtype=np.int64).reshape(-1)
    if len(labels) != len(scores):
        raise ValueError("labels and probabilities must have equal sample counts")
    confidence = scores.max(axis=1)
    correct = np.argmax(scores, axis=1) == labels
    error = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        upper_inclusive = index == bins - 1
        mask = (confidence >= edges[index]) & ((confidence <= edges[index + 1]) if upper_inclusive else (confidence < edges[index + 1]))
        if mask.any():
            error += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return error


@dataclass(frozen=True)
class CalibrationResult:
    temperature: float
    nll_before: float
    nll_after: float
    ece_before: float
    ece_after: float

    def to_dict(self) -> dict[str, float]:
        return {key: round(float(value), 8) for key, value in asdict(self).items()}


def fit_temperature(y_true: np.ndarray, probabilities: np.ndarray, bins: int = 15) -> CalibrationResult:
    scores = _validate_probabilities(probabilities)
    labels = np.asarray(y_true, dtype=np.int64).reshape(-1)
    candidates = np.geomspace(0.25, 5.0, 240)
    losses = np.asarray([negative_log_likelihood(labels, apply_temperature(scores, value)) for value in candidates])
    temperature = float(candidates[int(np.argmin(losses))])
    calibrated = apply_temperature(scores, temperature)
    return CalibrationResult(
        temperature=temperature,
        nll_before=negative_log_likelihood(labels, scores),
        nll_after=negative_log_likelihood(labels, calibrated),
        ece_before=expected_calibration_error(labels, scores, bins),
        ece_after=expected_calibration_error(labels, calibrated, bins),
    )
