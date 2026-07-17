import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow is not installed")
class ModelTests(unittest.TestCase):
    def test_custom_model_and_gradcam(self) -> None:
        from cnn_vision_lab.explain import make_gradcam_heatmap
        from cnn_vision_lab.models import build_custom_cnn

        model = build_custom_cnn((32, 32, 3), 4)
        batch = np.full((1, 32, 32, 3), 120, dtype=np.uint8)
        predictions = model(batch, training=False).numpy()
        heatmap, class_index = make_gradcam_heatmap(model, batch)
        self.assertEqual(predictions.shape, (1, 4))
        self.assertEqual(heatmap.ndim, 2)
        self.assertIn(class_index, range(4))
        self.assertTrue(np.isfinite(heatmap).all())


if __name__ == "__main__":
    unittest.main()
