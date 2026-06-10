"""
Task 0.2 (Part 2) — Fine-tune MiniCPM-V 4.6 on synthetic Indian invoices.

Two-step workflow:
    Step 1 — Upload dataset to HF Hub (run once, after generate_invoices.py):
        modal run finetune/train_minicpm_v.py::main_push

    Step 2 — Train:
        modal run finetune/train_minicpm_v.py

Publishes:
    build-small-hackathon/kirana-invoice-train-data             (HF dataset, reusable)
    naazimsnh02/minicpm-v-4-6-indian-invoice-extraction  (model GGUF)

Training approach:
    QLoRA via Unsloth on base openbmb/MiniCPM-V-4.6
    System prompt: "Extract invoice JSON"
    User turn: <image> + "Extract all invoice fields as JSON"
    Assistant turn: <annotation JSON>
"""

import json
import os
from pathlib import Path

import modal

app = modal.App("kirana-minicpm-v-finetune")

IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsm6", "libxext6")
    .pip_install(
        "unsloth>=2026.5.0",
        "huggingface_hub>=0.30.0",
        "datasets>=3.0.0",
        "torch>=2.3.0",
        "torchvision>=0.18.0",
        "transformers[torch]<=5.5.0",
        "trl>=0.9.0",
        "peft>=0.18.0",
        "pillow>=10.0.0",
    )
)

HF_SECRET = modal.Secret.from_name("hf-secret")

BASE_MODEL = "openbmb/MiniCPM-V-4.6"
HF_REPO = "naazimsnh02/minicpm-v-4-6-indian-invoice-extraction"
HF_DATASET_REPO = "build-small-hackathon/kirana-invoice-train-data"

ANNOTATIONS_PATH = "/data/synthetic_invoices/annotations.jsonl"
LORA_RANK = 16
MAX_SEQ_LENGTH = 2048
EPOCHS = 3
BATCH_SIZE = 4
GRAD_ACCUM = 4
LEARNING_RATE = 2e-4

SYSTEM_PROMPT = (
    "You are an invoice extraction assistant. "
    "Given an invoice image, extract all fields as valid JSON. "
    "Return ONLY the JSON object, no explanation."
)

JSON_SCHEMA = """{
  "invoice_number": "string",
  "supplier": "string",
  "date": "YYYY-MM-DD",
  "items": [
    {
      "product_raw": "string",
      "quantity": number,
      "unit_price": number,
      "gst_rate": number,
      "line_total": number
    }
  ],
  "grand_total": number,
  "extraction_warnings": []
}"""


# ─── Step 1: upload dataset ────────────────────────────────────────────────────

@app.function(
    image=IMAGE,
    timeout=3600,
    secrets=[HF_SECRET],
    volumes={"/data": modal.Volume.from_name("kirana-synth-data", create_if_missing=True)},
    memory=8192,
)
def push_dataset():
    """Build a HF dataset from the Modal volume and push to Hub.

    Uses flat image column (one Image() per row, not a nested list) so Arrow
    serialisation never encounters mixed list/non-list types.
    """
    from PIL import Image as PILImage
    from datasets import Dataset, Features, Value
    from datasets import Image as HFImage

    annotations = []
    with open(ANNOTATIONS_PATH) as f:
        for line in f:
            ann = json.loads(line.strip())
            img_path = os.path.join("/data", ann["image"])
            if os.path.exists(img_path):
                annotations.append(ann)

    print(f"Found {len(annotations)} images — loading...")
    images, responses = [], []
    for ann in annotations:
        try:
            img = PILImage.open(os.path.join("/data", ann["image"])).convert("RGB")
            images.append(img)
            responses.append(json.dumps(ann["invoice"], ensure_ascii=False))
        except Exception as e:
            print(f"  Skipping {ann['image']}: {e}")

    print(f"Building dataset from {len(images)} images...")
    features = Features({"image": HFImage(), "response": Value("string")})
    ds = Dataset.from_dict({"image": images, "response": responses}, features=features)

    split = ds.train_test_split(test_size=0.1, seed=42)
    split.push_to_hub(HF_DATASET_REPO, token=os.environ["HF_TOKEN"])
    print(
        f"Pushed: {len(split['train'])} train + {len(split['test'])} test"
        f"  →  {HF_DATASET_REPO}"
    )


# ─── Step 2: train ────────────────────────────────────────────────────────────

@app.function(
    image=IMAGE,
    gpu="A10G",
    timeout=14400,  # 4 hours
    secrets=[HF_SECRET],
    volumes={
        "/output": modal.Volume.from_name("kirana-minicpm-v-output", create_if_missing=True),
    },
    memory=32768,
)
def train():
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTTrainer, SFTConfig

    # Load the pre-built dataset from HF Hub.
    # image column is decoded to PIL on access; response is a plain string.
    hf_ds = load_dataset(HF_DATASET_REPO, token=os.environ["HF_TOKEN"])
    print(f"Dataset: {len(hf_ds['train'])} train, {len(hf_ds['test'])} eval")

    instruction = (
        f"Extract all invoice fields as JSON. Use this schema:\n{JSON_SCHEMA}"
    )

    def to_conversation(sample):
        # All content values are lists so Arrow infers a single consistent struct
        # type (struct<type, text?>) with a nullable text field — no mixed
        # list/non-list values at any nesting level.
        return {
            "messages": [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": SYSTEM_PROMPT}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},           # placeholder matched by collator
                        {"type": "text", "text": instruction},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": sample["response"]}],
                },
            ],
            # Single PIL Image per row (flat, not wrapped in a list).
            # Arrow stores this as Image() — no nested-list serialisation issue.
            "images": sample["image"],
        }

    train_dataset = hf_ds["train"].map(
        to_conversation, remove_columns=hf_ds["train"].column_names
    )
    eval_dataset = hf_ds["test"].map(
        to_conversation, remove_columns=hf_ds["test"].column_names
    )

    # --- Load model with Unsloth ---
    model, tokenizer = FastVisionModel.from_pretrained(
        BASE_MODEL,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=True,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=LORA_RANK,
        lora_alpha=LORA_RANK,
        lora_dropout=0,
        bias="none",
        random_state=42,
    )

    # UnslothVisionDataCollator handles apply_chat_template + image injection
    # at batch time; remove_unused_columns=False keeps the images column.
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=SFTConfig(
            output_dir="/output/minicpm-v-sft",
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM,
            warmup_steps=10,
            num_train_epochs=EPOCHS,
            learning_rate=LEARNING_RATE,
            fp16=False,
            bf16=True,
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            report_to="none",
            max_seq_length=MAX_SEQ_LENGTH,
            remove_unused_columns=False,
        ),
    )
    trainer.train()
    print("Training complete")

    # --- Save merged model ---
    model.save_pretrained_merged(
        "/output/minicpm-v-merged", tokenizer, save_method="merged_16bit"
    )

    # --- Export to GGUF Q4_K_M ---
    model.save_pretrained_gguf(
        "/output/minicpm-v-gguf",
        tokenizer,
        quantization_method="q4_k_m",
    )
    print("GGUF export complete")

    # --- Publish model to HF Hub ---
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(HF_REPO, repo_type="model", exist_ok=True)

    gguf_dir = Path("/output/minicpm-v-gguf")
    for f in gguf_dir.glob("*.gguf"):
        print(f"Uploading {f.name}...")
        api.upload_file(path_or_fileobj=str(f), path_in_repo=f.name, repo_id=HF_REPO)

    model_card = f"""---
license: apache-2.0
base_model: {BASE_MODEL}
datasets:
  - {HF_DATASET_REPO}
tags:
  - invoice-extraction
  - indian-fmcg
  - gguf
  - minicpm-v
  - ocr
  - qlora
---

# MiniCPM-V 4.6 — Indian Invoice Extraction

Fine-tuned [{BASE_MODEL}](https://huggingface.co/{BASE_MODEL}) for structured extraction
from Indian distributor invoices (printed GST bills, Tally exports, WhatsApp screenshots,
handwritten bills).

## Usage

```python
from llama_cpp import Llama
from llama_cpp.llama_chat_format import MiniCPMv26ChatHandler

handler = MiniCPMv26ChatHandler(clip_model_path="mmproj.gguf")
llm = Llama(model_path="model.gguf", chat_handler=handler, n_ctx=4096)
```

## Training

- Base model: {BASE_MODEL}
- Method: QLoRA (rank {LORA_RANK}) via Unsloth on Modal A10G
- Dataset: [{HF_DATASET_REPO}](https://huggingface.co/datasets/{HF_DATASET_REPO}) — 500 synthetic Indian invoices (4 formats × 10 suppliers)
- Part of: Kirana Detective AI (HuggingFace Build Small Hackathon 2026)
"""
    api.upload_file(
        path_or_fileobj=model_card.encode(),
        path_in_repo="README.md",
        repo_id=HF_REPO,
    )
    print(f"Published to {HF_REPO}")


# ─── Local entrypoints ─────────────────────────────────────────────────────────

@app.local_entrypoint()
def main():
    train.remote()


@app.local_entrypoint()
def main_push():
    push_dataset.remote()
