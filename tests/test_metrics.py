from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ElementTree

import numpy as np

from cnn_vision_lab.metrics import classification_metrics, confusion_matrix, render_confusion_matrix_svg


class MetricsTests(unittest.TestCase):
    def test_confusion_matrix_orientation(self) -> None:
        matrix = confusion_matrix(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2]), 3)
        np.testing.assert_array_equal(matrix, np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]]))

    def test_classification_summary(self) -> None:
        probabilities = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3]])
        metrics = classification_metrics(np.array([0, 1, 1]), probabilities, ("zero", "one"))
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3, places=6)
        self.assertIn("macro_f1", metrics)
        self.assertEqual(metrics["per_class"]["one"]["support"], 2)

    def test_rejects_mismatched_shapes(self) -> None:
        with self.assertRaises(ValueError):
            classification_metrics(np.array([0]), np.zeros((2, 2)), ("a", "b"))

    def test_svg_column_labels_are_horizontal_and_wrapped(self) -> None:
        names = ("t-shirt/top", "trouser", "ankle boot")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "matrix.svg"
            render_confusion_matrix_svg(np.eye(3, dtype=int), names, destination)
            payload = destination.read_text(encoding="utf-8")
            ElementTree.parse(destination)

        self.assertNotIn("rotate(-38", payload)
        self.assertIn('class="column-label"', payload)
        self.assertIn(">t-shirt</tspan>", payload)
        self.assertIn(">top</tspan>", payload)
        self.assertIn(">ankle</tspan>", payload)
        self.assertIn(">boot</tspan>", payload)


if __name__ == "__main__":
    unittest.main()
