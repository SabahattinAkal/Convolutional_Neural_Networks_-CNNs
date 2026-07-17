"""FastAPI inference demo backed by a trained Keras model."""

from __future__ import annotations

import base64
from functools import lru_cache
from io import BytesIO
import json
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image

from cnn_vision_lab.explain import make_gradcam_heatmap, overlay_heatmap
from cnn_vision_lab.inference import prepare_image, top_predictions


app = FastAPI(title="CNN Vision Lab", version="1.0.0")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.keras"))
METADATA_PATH = Path(os.getenv("MODEL_METADATA", "artifacts/metadata.json"))
CALIBRATION_PATH = Path(os.getenv("MODEL_CALIBRATION", "artifacts/calibration.json"))


HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>CNN Vision Lab</title><style>body{font:16px system-ui;max-width:900px;margin:48px auto;padding:0 20px;background:#0b1020;color:#f8fafc}
.card{background:#172033;padding:24px;border-radius:18px}input,button{margin:8px;padding:10px}button{background:#a78bfa;border:0;border-radius:9px;font-weight:700}
img{max-width:100%;margin-top:20px;border-radius:12px}</style></head><body><div class="card"><h1>CNN Vision Lab</h1>
<p>Upload an image for top-k classification and Grad-CAM explanation. Train a model first and mount its artifacts.</p>
<input id="file" type="file" accept="image/*"><button onclick="run()">Predict</button><pre id="predictions"></pre><img id="gradcam"></div><script>
async function run(){const f=document.querySelector('#file').files[0];if(!f)return alert('Choose an image');const b=new FormData();b.append('file',f);
const r=await fetch('/api/predict',{method:'POST',body:b});const d=await r.json();if(!r.ok)return alert(d.detail);document.querySelector('#predictions').textContent=JSON.stringify(d.predictions,null,2);
document.querySelector('#gradcam').src='data:image/png;base64,'+d.gradcam_base64;}</script></body></html>"""


@lru_cache(maxsize=1)
def load_runtime():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Train a model and provide model.keras plus metadata.json")
    import tensorflow as tf

    model = tf.keras.models.load_model(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    calibration = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8")) if CALIBRATION_PATH.exists() else None
    return model, metadata, calibration


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "model_ready": MODEL_PATH.exists() and METADATA_PATH.exists()}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, object]:
    payload = await file.read()
    if len(payload) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image must be smaller than 10 MB")
    try:
        image = Image.open(BytesIO(payload)).convert("RGB")
        model, metadata, calibration = load_runtime()
    except (OSError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400 if isinstance(exc, OSError) else 503, detail=str(exc)) from exc
    batch = prepare_image(image, model)
    probabilities = model.predict(batch, verbose=0)[0]
    if calibration:
        from cnn_vision_lab.calibration import apply_temperature

        probabilities = apply_temperature(probabilities[None, :], float(calibration["temperature"]))[0]
    heatmap, _ = make_gradcam_heatmap(model, batch)
    overlay = overlay_heatmap(image, heatmap)
    buffer = BytesIO()
    overlay.save(buffer, format="PNG")
    return {
        "predictions": top_predictions(probabilities, metadata["class_names"], 3),
        "gradcam_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }
