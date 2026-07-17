# Model Card — CNN Vision Lab

## Intended use

Educational image-classification experiments, architecture comparisons, reproducible evaluation, and explainability demonstrations. The models are not intended for safety-critical, biometric, medical, or autonomous decisions.

## Reference experiment

- Dataset: Fashion-MNIST
- Bounded subset: 5,000 development images and 1,000 balanced test images
- Development split: 4,250 train / 750 validation
- Seed: 42
- Architecture: custom three-block CNN
- Epochs: 12
- Test accuracy: 82.20%
- Macro F1: 81.62%

This is a portfolio-scale reproducibility run, not a full-dataset state-of-the-art claim. Exact per-class results are stored in `assets/demo/metrics.json`.

## Reliability

Version 1.1 adds validation-set temperature scaling, negative log-likelihood, and expected calibration error. Calibration can improve probability reliability but does not detect every out-of-distribution input and does not make a wrong prediction safe.

## Limitations

- Educational benchmark images differ strongly from real photographs.
- Fashion-MNIST has limited visual diversity and no demographic context.
- Grad-CAM is qualitative and can be unstable under model or preprocessing changes.
- Softmax confidence is not a guarantee; downstream applications need domain validation and rejection thresholds.

## Deployment

Saved Keras models can be exported to dynamically quantized TensorFlow Lite with `cnn-vision-lab export`. Validate numerical parity and latency on the actual target device before release.
