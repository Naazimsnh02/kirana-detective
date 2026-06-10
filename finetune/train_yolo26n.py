"""
Task 0.1 — Fine-tune YOLO26n on Indian Grocery Object Detection dataset.

Run on Modal (A10G GPU, ~1-2 hours):
    modal run finetune/train_yolo26n.py

Publishes:
    naazimsnh02/yolo26n-indian-fmcg-detection
        yolo26n_fmcg.onnx
        class_names.json
        model card

Prerequisites:
    ROBOFLOW_API_KEY in env (for dataset download)
    HF_TOKEN in env (for HF Hub publish)
    modal token set
"""

import json
import os

import modal

app = modal.App("kirana-yolo26n-finetune")

IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    # libGL.so.1 is required by opencv-python (pulled in by ultralytics)
    # libglib2.0-0 is required by libGL on Debian slim
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "ultralytics>=8.4.0",
        "roboflow>=1.1.0",
        "huggingface_hub>=0.30.0",
        "onnx>=1.16.0",
        "onnxruntime>=1.18.0",
    )
)

ROBOFLOW_API_KEY = modal.Secret.from_name("roboflow-secret")
HF_SECRET = modal.Secret.from_name("hf-secret")

# Roboflow dataset: Indian Grocery Object Detection (AgentSK47)
# https://universe.roboflow.com/agentsk47/indian-grocery-object-detection-mfsnx
ROBOFLOW_WORKSPACE = "agentsk47"
ROBOFLOW_PROJECT = "indian-grocery-object-detection-mfsnx"
ROBOFLOW_VERSION = 1

HF_REPO = "naazimsnh02/yolo26n-indian-fmcg-detection"

# YOLO model name — update if Ultralytics renames the YOLO26 nano checkpoint
YOLO_BASE_MODEL = "yolo26n.pt"
YOLO_FALLBACK = "yolo11n.pt"  # use if yolo26n is not yet released

EPOCHS = 100
IMG_SIZE = 640
BATCH = 16


@app.function(
    image=IMAGE,
    gpu="A10G",
    timeout=7200,
    secrets=[ROBOFLOW_API_KEY, HF_SECRET],
    volumes={"/output": modal.Volume.from_name("kirana-yolo-output", create_if_missing=True)},
)
def train():
    import shutil
    from pathlib import Path

    from roboflow import Roboflow
    from ultralytics import YOLO
    from huggingface_hub import HfApi

    # --- Download dataset from Roboflow ---
    rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
    project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
    dataset = project.version(ROBOFLOW_VERSION).download("yolov8", location="/data/indian-grocery")

    data_yaml = "/data/indian-grocery/data.yaml"
    print(f"Dataset downloaded to {dataset.location}")

    # --- Load model ---
    try:
        model = YOLO(YOLO_BASE_MODEL)
        print(f"Loaded base model: {YOLO_BASE_MODEL}")
    except Exception:
        print(f"YOLO26n not found, falling back to {YOLO_FALLBACK}")
        model = YOLO(YOLO_FALLBACK)

    # --- Train ---
    results = model.train(
        data=data_yaml,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        project="/output/runs",
        name="yolo26n_fmcg",
        exist_ok=True,
        device=0,
        patience=20,
        save=True,
        plots=True,
    )
    print(f"Training complete. Best mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")

    best_pt = Path("/output/runs/yolo26n_fmcg/weights/best.pt")

    # --- Export to ONNX ---
    export_model = YOLO(str(best_pt))
    onnx_path = export_model.export(format="onnx", imgsz=IMG_SIZE, opset=12, simplify=True)
    shutil.copy(str(onnx_path), "/output/yolo26n_fmcg.onnx")
    print(f"Exported ONNX to {onnx_path}")

    # --- Save class names ---
    import yaml
    with open(data_yaml) as f:
        data_cfg = yaml.safe_load(f)
    class_names = data_cfg.get("names", {})
    if isinstance(class_names, dict):
        class_names = [class_names[i] for i in sorted(class_names.keys())]
    with open("/output/class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"Saved {len(class_names)} class names")

    # --- Publish to HF Hub ---
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(HF_REPO, repo_type="model", exist_ok=True)

    api.upload_file(path_or_fileobj="/output/yolo26n_fmcg.onnx", path_in_repo="yolo26n_fmcg.onnx", repo_id=HF_REPO)
    api.upload_file(path_or_fileobj="/output/class_names.json", path_in_repo="class_names.json", repo_id=HF_REPO)

    # Upload model card
    model_card = f"""---
license: apache-2.0
tags:
  - object-detection
  - yolo
  - indian-fmcg
  - onnx
  - ultralytics
---

# YOLO26n Indian FMCG Detection

Fine-tuned YOLO26n on the [Indian Grocery Object Detection](https://universe.roboflow.com/agentsk47/indian-grocery-object-detection-mfsnx) dataset from Roboflow.

## Classes ({len(class_names)} total)

{chr(10).join(f"- {name}" for name in class_names[:30])}
{"..." if len(class_names) > 30 else ""}

## Usage

```python
import onnxruntime as ort
import json

session = ort.InferenceSession("yolo26n_fmcg.onnx", providers=["CPUExecutionProvider"])
class_names = json.load(open("class_names.json"))
```

## Training

- Base model: YOLO26n (Ultralytics)
- Dataset: Indian Grocery Object Detection (Roboflow, {ROBOFLOW_VERSION} version)
- Epochs: {EPOCHS}, img_size: {IMG_SIZE}x{IMG_SIZE}
- Platform: Modal A10G GPU
- Part of: Kirana Detective AI (HuggingFace Build Small Hackathon 2026)
"""
    api.upload_file(
        path_or_fileobj=model_card.encode(),
        path_in_repo="README.md",
        repo_id=HF_REPO,
    )
    print(f"Published to {HF_REPO}")
    return {"class_count": len(class_names), "onnx_path": "/output/yolo26n_fmcg.onnx"}


@app.local_entrypoint()
def main():
    result = train.remote()
    print(f"Done: {result}")
