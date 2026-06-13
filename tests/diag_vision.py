"""Local diagnostic for the MiniCPM-V invoice extractor.

Loads the merged vision model the same way app.py does (CPU, float32 — matching
the HF Space), then runs the REAL extractor code path on the sample images and
prints the raw model output + parsed JSON so we can see why extraction is empty.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

# Make project root importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoProcessor

from agents.invoice_extractor import (
    _call_llm_with_image,
    _parse_llm_json,
    _dict_to_invoice,
    _EXTRACT_PROMPT,
)

_BASE_REPO = "openbmb/MiniCPM-V-4.6"
_MERGED_REPO = "build-small-hackathon/minicpm-v-4-6-indian-invoice-extraction-merged"

try:
    from transformers import AutoModelForImageTextToText as VisionModel
except ImportError:
    from transformers import AutoModelForMultimodalLM as VisionModel


def load_vision():
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[load] device={device} dtype={dtype}")
    kwargs = {"trust_remote_code": True, "torch_dtype": dtype}
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    t = time.time()
    model = VisionModel.from_pretrained(_MERGED_REPO, **kwargs)
    if not torch.cuda.is_available():
        model.to(device)
    model.eval()
    proc = AutoProcessor.from_pretrained(_BASE_REPO, trust_remote_code=True)
    print(f"[load] model+processor ready in {time.time()-t:.1f}s")
    print(f"[load] model class: {type(model).__name__}")
    print(f"[load] processor class: {type(proc).__name__}")
    return model, proc


def run(llm, img_path: Path):
    print("\n" + "=" * 70)
    print(f"IMAGE: {img_path.name}  ({img_path.stat().st_size//1024} KB)")
    print("=" * 70)
    image_bytes = img_path.read_bytes()
    t = time.time()
    raw = _call_llm_with_image(llm, image_bytes, _EXTRACT_PROMPT)
    dt = time.time() - t
    print(f"[generate] took {dt:.1f}s, output length = {len(raw)} chars")
    print("----- RAW MODEL OUTPUT (repr) -----")
    print(repr(raw))
    print("----- RAW MODEL OUTPUT (text) -----")
    print(raw)
    print("----- PARSE ATTEMPT -----")
    try:
        data = _parse_llm_json(raw)
        inv = _dict_to_invoice(data)
        print(f"[parse] OK — {len(inv.items)} items, supplier={inv.supplier!r}, "
              f"invoice#={inv.invoice_number!r}, grand_total={inv.grand_total}")
        for it in inv.items[:10]:
            print("   -", it)
    except Exception as e:
        print(f"[parse] FAILED: {type(e).__name__}: {e}")


def main():
    llm = load_vision()
    samples_dir = Path(__file__).resolve().parent
    targets = [p for p in (samples_dir / "invoice.png", samples_dir / "delivery.png") if p.exists()]
    if not targets:
        print("No sample images found in", samples_dir)
        return
    for p in targets:
        run(llm, p)


if __name__ == "__main__":
    main()
