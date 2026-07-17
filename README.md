# CNN Vision Lab

[![CI](https://github.com/SabahattinAkal/Convolutional_Neural_Networks_-CNNs/actions/workflows/ci.yml/badge.svg)](https://github.com/SabahattinAkal/Convolutional_Neural_Networks_-CNNs/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Erasmus AI Rebuild Series — Original 2022, rebuilt 2026**

This repository is a ground-up 2026 rebuild of an early image-loading exercise created during my high-school Erasmus program in 2022. The untouched seven-line implementation is preserved in the `archive/erasmus-2022` branch and the `erasmus-2022-original` tag.

CNN Vision Lab is now a real, reproducible image-classification project: built-in datasets, a custom convolutional network, MobileNetV2 transfer learning, augmentation, early stopping, class-level metrics, an SVG confusion matrix, saved-model inference, Grad-CAM explanations, a browser demo, tests, Docker, and CI.

## Verified experiment

The committed report comes from an intentionally bounded Fashion-MNIST run, not from a claimed full-dataset benchmark:

| Split / metric | Value |
|---|---:|
| Training subset after split | 4,250 images |
| Validation subset | 750 images |
| Held-out balanced test subset | 1,000 images |
| Epochs | 12 |
| Test accuracy | **82.20%** |
| Macro F1 | **81.62%** |
| Seed | 42 |

![Fashion-MNIST confusion matrix](assets/demo/confusion-matrix.svg)

### Explainable prediction

<p align="center">
  <img src="assets/demo/fashion-sample.png" alt="Fashion-MNIST ankle boot sample" width="240">
  <img src="assets/demo/gradcam.png" alt="Grad-CAM heatmap over the ankle boot" width="240">
</p>

For this held-out ankle-boot example, the model predicted `ankle boot` with `0.999814` confidence. That probability is a softmax score, not a calibrated real-world guarantee. The Grad-CAM overlay highlights the spatial features that most influenced the selected class. See the committed [metrics.json](assets/demo/metrics.json) and [prediction report](assets/demo/prediction.json).

## Reliability and portable deployment

Version 1.1 fits a scalar temperature on validation predictions and records negative log-likelihood (NLL) plus expected calibration error (ECE). The reference run selected temperature `1.0700`: validation NLL improved from `0.41162` to `0.41080`; ECE changed from `0.01962` to `0.02067`. Temperature is therefore selected for likelihood—not advertised as an ECE improvement.

The complete [calibration report](assets/demo/calibration.json) is consumed automatically by the CLI and web app when present.

```powershell
# Export a dynamically quantized portable model
cnn-vision-lab export `
  --model-path artifacts\model.keras `
  --output artifacts\model.tflite `
  --quantization dynamic
```

A verified 319,168-byte TFLite artifact is included at [assets/models/fashion-mnist-custom-dynamic.tflite](assets/models/fashion-mnist-custom-dynamic.tflite). SHA-256: `39F1D6EE5595C0331F1B55558E57F6E711CE881C08447A94FF61A87F35FCEF08`.

Transfer-learning runs can add a second low-learning-rate stage with `--fine-tune-epochs` and `--unfreeze-layers`; BatchNorm layers remain frozen to reduce small-batch instability. Read [MODEL_CARD.md](MODEL_CARD.md) before reuse.

## 2022 → 2026

| Original exercise | Rebuilt project |
|---|---|
| Loaded `lena.png` and printed its shape | Complete train/validation/test pipeline |
| No neural network | Custom CNN + MobileNetV2 transfer learning |
| No training or prediction | Checkpoints, early stopping and saved-model inference |
| No evaluation | Accuracy, precision, recall, F1 and confusion matrix |
| No explanation | Grad-CAM heatmap overlay |
| One script | Installable CLI, web API, Docker, tests and CI |

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
cnn-vision-lab inspect lena.png
```

Train the custom CNN on CIFAR-10:

```powershell
cnn-vision-lab train --dataset cifar10 --model custom --epochs 20 --output artifacts
```

Run a quick pipeline check on a balanced subset:

```powershell
cnn-vision-lab train --dataset fashion_mnist --model custom --epochs 2 --train-limit 2000 --test-limit 500
```

Transfer learning downloads ImageNet MobileNetV2 weights on first use:

```powershell
cnn-vision-lab train --dataset cifar10 --model transfer --epochs 12
```

For a fully offline architecture smoke test, use `--transfer-weights none`.

Reproduce the committed Fashion-MNIST report:

```powershell
cnn-vision-lab train `
  --dataset fashion_mnist `
  --model custom `
  --epochs 12 `
  --batch-size 64 `
  --train-limit 5000 `
  --test-limit 1000 `
  --seed 42 `
  --output artifacts-readme
```

## Predict and explain

```powershell
cnn-vision-lab predict path\to\image.png `
  --model-path artifacts\model.keras `
  --metadata artifacts\metadata.json `
  --gradcam artifacts\gradcam.png
```

Training writes `best.keras`, `model.keras`, `metadata.json`, `history.json`, `metrics.json`, and `confusion_matrix.svg`. Prediction prints top-k probabilities and saves a Grad-CAM overlay showing the spatial evidence behind the selected class.

## Web demo and Docker

```powershell
pip install -e ".[web]"
uvicorn app.main:app --reload

docker build -t cnn-vision-lab .
docker run --rm -p 8000:8000 -v ${PWD}\artifacts:/models cnn-vision-lab
```

Open `http://127.0.0.1:8000`; API documentation is at `/docs`. The container expects `/models/model.keras` and `/models/metadata.json`.

## Reproducibility and evaluation

- A single seed controls Python-facing TensorFlow and data-split randomness.
- Validation data is split before training; test data is used only for final metrics.
- Data augmentation runs only in training mode.
- Macro metrics prevent a large class from hiding poor minority-class performance.
- The `--train-limit` option samples every class before filling the remainder.

## Architecture and project map

The custom network uses three two-convolution blocks, max pooling, light dropout, global average pooling, and a compact dense feature head. The transfer-learning option resizes inputs for a frozen ImageNet MobileNetV2 backbone.

```text
src/cnn_vision_lab/
├── data.py          # datasets and reproducible train/validation/test splits
├── models.py        # custom CNN and MobileNetV2 transfer model
├── metrics.py       # class metrics and SVG confusion matrix
├── calibration.py   # temperature scaling, NLL, ECE
├── export.py        # TensorFlow Lite conversion
├── inference.py     # image preparation and top-k predictions
├── explain.py       # Grad-CAM and heatmap overlay
└── cli.py           # train, predict, inspect, export commands
app/main.py          # FastAPI inference demo
tests/               # metrics, model, and explainability checks
assets/demo/         # held-out sample, Grad-CAM, metrics, confusion matrix
```

Run tests with:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

## Türkçe

Bu depo, 2022 yılında lise Erasmus programı sırasında yalnızca `lena.png` dosyasını açıp tensör boyutunu yazdıran çalışmanın 2026'da sıfırdan hazırlanmış modern sürümüdür. Orijinal kod `archive/erasmus-2022` dalında ve `erasmus-2022-original` etiketinde korunur.

Yeni sürüm gerçek bir CNN eğitim/değerlendirme hattı sunar: özel CNN ve transfer learning, veri artırma, erken durdurma, precision/recall/F1, confusion matrix, kayıtlı modelle tahmin ve Grad-CAM açıklaması. README'deki %82,20 test sonucu, seed `42` ile alınmış 5.000 eğitim ve 1.000 test örnekli sınırlı/tekrarlanabilir koşuya aittir; tam Fashion-MNIST benchmark sonucu gibi sunulmaz.

## Limitations

- CIFAR-10 and Fashion-MNIST are educational benchmarks, not deployment-domain data.
- Grad-CAM is a qualitative explanation and does not prove causal reasoning.
- CPU training is supported but a GPU is recommended for the full transfer-learning run.
- Real deployment requires domain-specific data, drift monitoring, and calibrated confidence thresholds.

## Open-source use

Released under the [MIT License](LICENSE). Contributions and responsible disclosure are documented in [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). The bundled model is educational and must not be used for safety-critical, biometric, medical, or autonomous decisions.
