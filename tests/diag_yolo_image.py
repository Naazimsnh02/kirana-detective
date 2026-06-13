"""Show exactly what YOLO detects in a delivery image (correct [N,6] parsing).

Usage:
    python samples/diag_yolo_image.py samples/delivery_test.png
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from huggingface_hub import hf_hub_download
import onnxruntime as ort
from catalog import get_catalog
from agents.visual_counter import VisualCounterAgent

img_path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "samples" / "delivery.png")
cat = get_catalog()
cn = json.load(open(hf_hub_download("build-small-hackathon/yolo26n-indian-fmcg-detection", "class_names.json"), encoding="utf-8"))
sess = ort.InferenceSession(hf_hub_download("build-small-hackathon/yolo26n-indian-fmcg-detection", "yolo26n_fmcg.onnx"), providers=["CPUExecutionProvider"])
vc = VisualCounterAgent(sess, cn)

inp, _ = vc._preprocess(img_path)                 # letterbox + /255
out = sess.run(None, {sess.get_inputs()[0].name: inp})[0][0]   # [300, 6] = x1,y1,x2,y2,conf,cls
conf = out[:, 4]
print(f"IMAGE: {img_path}")
print(f"max confidence: {conf.max():.3f}")

print("\nTop-12 detections by confidence:")
for i in conf.argsort()[::-1][:12]:
    name = cn[int(out[i, 5])]
    print(f"   conf={out[i,4]:.3f}  {name:38s} -> catalog: {cat.lookup_alias(name)}")

for thr in (0.25, 0.15, 0.10):
    counts = {}
    for i in np.where(conf > thr)[0]:
        name = cn[int(out[i, 5])]
        counts[name] = counts.get(name, 0) + 1
    mapped = {k: v for k, v in counts.items() if cat.lookup_alias(k)}
    print(f"\n--- conf>{thr}: {sum(counts.values())} detections, {len(counts)} classes; "
          f"{sum(mapped.values())} map to catalog ---")
    for k, v in sorted(counts.items(), key=lambda x: -x[1])[:10]:
        print(f"   {v:3d}x  {k:38s} -> {cat.lookup_alias(k)}")

counts, low, _ = vc.count_photos([img_path], "diag")   # app path (conf>0.25)
print(f"\n=== app result (conf>0.25): {counts} ===")
