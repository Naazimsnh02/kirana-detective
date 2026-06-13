"""Smoke-test the text normalizer (llama-cpp) and YOLO (onnx) locally."""
from __future__ import annotations
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from huggingface_hub import hf_hub_download
from catalog import get_catalog

CAT = get_catalog()

print("=" * 60, "\nTEXT MODEL (MiniCPM5-1B normalizer via llama-cpp)\n", "=" * 60)
from llama_cpp import Llama
p = hf_hub_download("build-small-hackathon/minicpm5-1b-indian-fmcg-normalizer",
                    "MiniCPM5-1B.Q4_K_M.gguf")
t = time.time()
text_llm = Llama(model_path=p, n_ctx=8192, n_threads=4, verbose=False)
print(f"[text] loaded in {time.time()-t:.1f}s")
from agents.product_matcher import ProductMatcherAgent
matcher = ProductMatcherAgent(text_llm, CAT)
for raw in ["Surf Excel Easy Wash 1kg", "Rin Detergent Bar 250g (pack 4)", "Wheel Active 500g"]:
    t = time.time()
    norm, pid = matcher.normalize_single(raw)
    print(f"[text] {raw!r:40s} -> id={pid!r} name={norm!r}  ({time.time()-t:.1f}s)")

print("\n" + "=" * 60, "\nYOLO MODEL (yolo26n onnx detector)\n", "=" * 60)
import onnxruntime as ort
onnx_path = hf_hub_download("build-small-hackathon/yolo26n-indian-fmcg-detection", "yolo26n_fmcg.onnx")
cn_path = hf_hub_download("build-small-hackathon/yolo26n-indian-fmcg-detection", "class_names.json")
class_names = json.load(open(cn_path, encoding="utf-8"))
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
print(f"[yolo] session ready, {len(class_names)} classes")
from agents.visual_counter import VisualCounterAgent
vc = VisualCounterAgent(sess, class_names)
img = ROOT / "samples" / "delivery.png"
t = time.time()
counts, low_conf, trace = vc.count_photos([str(img)], "diag-run")
print(f"[yolo] delivery.png -> {sum(counts.values())} detections in {time.time()-t:.1f}s")
print(f"[yolo] counts: {dict(list(counts.items())[:15])}")
print(f"[yolo] low_confidence_photos: {low_conf}")
print(f"[yolo] trace: {trace.output_summary}")
