import unittest

import numpy as np

from cnn_vision_lab.calibration import apply_temperature, expected_calibration_error, fit_temperature


class CalibrationTests(unittest.TestCase):
    def test_temperature_preserves_shape_and_normalization(self) -> None:
        scores = np.array([[0.9, 0.1], [0.4, 0.6]])
        calibrated = apply_temperature(scores, 2.0)
        self.assertEqual(calibrated.shape, scores.shape)
        np.testing.assert_allclose(calibrated.sum(axis=1), 1.0)
        self.assertLess(calibrated[0, 0], scores[0, 0])

    def test_fitting_does_not_increase_validation_nll(self) -> None:
        labels = np.array([0, 1, 1, 0])
        scores = np.array([[0.99, 0.01], [0.8, 0.2], [0.1, 0.9], [0.7, 0.3]])
        result = fit_temperature(labels, scores)
        self.assertLessEqual(result.nll_after, result.nll_before)
        self.assertGreater(result.temperature, 0)

    def test_ece_is_bounded(self) -> None:
        value = expected_calibration_error(np.array([0, 1]), np.array([[0.8, 0.2], [0.2, 0.8]]))
        self.assertGreaterEqual(value, 0)
        self.assertLessEqual(value, 1)


if __name__ == "__main__":
    unittest.main()
