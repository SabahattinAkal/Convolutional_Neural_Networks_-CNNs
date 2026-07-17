# CNN Vision Lab

**Erasmus AI Rebuild Series — Original 2022, rebuilt 2026**

This repository is a ground-up 2026 rebuild of an early image-loading exercise created during my high-school Erasmus program in 2022. The untouched seven-line implementation is preserved in the `archive/erasmus-2022` branch and the `erasmus-2022-original` tag.

CNN Vision Lab is now a real, reproducible image-classification project: built-in datasets, a custom convolutional network, MobileNetV2 transfer learning, augmentation, early stopping, class-level metrics, an SVG confusion matrix, saved-model inference, Grad-CAM explanations, a browser demo, tests, Docker, and CI.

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

Run tests with:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

## Türkçe

Bu depo, 2022 yılında lise Erasmus programı sırasında yalnızca `lena.png` dosyasını açıp tensör boyutunu yazdıran çalışmanın 2026'da sıfırdan hazırlanmış modern sürümüdür. Orijinal kod `archive/erasmus-2022` dalında ve `erasmus-2022-original` etiketinde korunur.

Yeni sürüm gerçek bir CNN eğitim/değerlendirme hattı sunar: özel CNN ve transfer learning, veri artırma, erken durdurma, precision/recall/F1, confusion matrix, kayıtlı modelle tahmin ve Grad-CAM açıklaması.

## Limitations

- CIFAR-10 and Fashion-MNIST are educational benchmarks, not deployment-domain data.
- Grad-CAM is a qualitative explanation and does not prove causal reasoning.
- CPU training is supported but a GPU is recommended for the full transfer-learning run.
- Real deployment requires domain-specific data, drift monitoring, and calibrated confidence thresholds.
