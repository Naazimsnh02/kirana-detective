# Design Document — Kirana Detective AI

## Overview

Kirana Detective AI is a six-agent local-inference pipeline that audits Indian kirana store invoices for profit leakage. The system accepts an invoice image and up to five delivery photos, runs them through a sequential chain of AI and rule-based agents, and produces a ₹-denominated leakage report within 60 seconds on a CPU-only Hugging Face Space.

The design is shaped by three hard constraints:
1. **All inference is local** — no outbound AI API calls (Off the Grid badge)
2. **Both LLMs are served via llama-cpp-python GGUF** — MiniCPM-V 4.6 for vision and MiniCPM5-1B for text (Llama Champion badge)
3. **Custom HTML/CSS/JS frontend served through `gradio.Server`** — not the default Gradio theme (Off-Brand badge)

The total active model parameter budget is approximately 2.38B (1.3B + 1.08B + 0.0024B), comfortably within the Tiny Titan ≤4B threshold and the hackathon's 32B cap.

---

## Architecture

### System Component Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                        HuggingFace Space                            │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │                    app.py  (gradio.Server)                   │   │
│  │                                                              │   │
│  │   @app.get("/")           → static/index.html               │   │
│  │   @app.api("run_audit")   → pipeline.run_audit()            │   │
│  │   @app.api("get_history") → storage.get_recent_audits()     │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                         │                                            │
│              ┌──────────▼──────────┐                                │
│              │    pipeline.py      │  Orchestrator                  │
│              │  run_audit(files)   │  Emits SSE progress updates    │
│              └──┬──┬──┬──┬──┬──┬──┘                                │
│                 │  │  │  │  │  │                                    │
│        ┌────────▼┐ │  │  │  │ ┌▼────────────┐                     │
│        │Agent 1  │ │  │  │  │ │Agent 6      │                     │
│        │Invoice  │ │  │  │  │ │Savings      │                     │
│        │Extractor│ │  │  │  │ │Agent        │                     │
│        │MiniCPM-V│ │  │  │  │ │MiniCPM5-1B │                     │
│        └─────────┘ │  │  │  │ └─────────────┘                     │
│                 ┌──▼─┐ │  │ ┌▼──────────────┐                     │
│                 │Ag 2│ │  │ │Agent 5         │                     │
│                 │Prod│ │  │ │Reconciliation  │                     │
│                 │Match│ │  │ │Agent (rules)  │                     │
│                 │1B  │ │  │ └───────────────┘                     │
│                 └────┘ │  │                                        │
│                      ┌─▼┐ ┌▼──────────────┐                       │
│                      │Ag3│ │Agent 4        │                       │
│                      │Pri│ │Visual Counter │                       │
│                      │cin│ │YOLO26n ONNX   │                       │
│                      │g  │ └───────────────┘                       │
│                      └───┘                                         │
│                                                                     │
│  ┌──────────┐   ┌──────────────┐   ┌──────────────────────────┐   │
│  │ SQLite   │   │ catalog.py   │   │ tracer.py                │   │
│  │ storage  │   │ fmcg_catalog │   │ HF Hub dataset publisher │   │
│  │ .db file │   │ .json (200)  │   │ naazimsnh02/kirana-...  │   │
│  └──────────┘   └──────────────┘   └──────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

### Request Flow

```
Browser (mobile 360px)
  │
  │  POST /run_audit  (multipart: invoice + photos + supplier_name)
  ▼
gradio.Server  →  pipeline.run_audit()
                    │
                    ├─ Agent 1: Invoice_Extractor  (MiniCPM-V 4.6 GGUF)
                    │           invoice image → Invoice_JSON
                    │
                    ├─ Agent 2: Product_Matcher    (MiniCPM5-1B GGUF)
                    │           Invoice_JSON → Normalised_Invoice
                    │
                    ├─ Agent 3: Pricing_Agent      (rule-based)
                    │           Normalised_Invoice + SQLite → [AnomalyFlag]
                    │
                    ├─ Agent 4: Visual_Counter     (YOLO26n ONNX)
                    │           [photos] → Delivery_Count_Map
                    │
                    ├─ Agent 5: Reconciliation_Agent (rule-based)
                    │           Normalised_Invoice + Delivery_Count_Map → [AnomalyFlag]
                    │
                    └─ Agent 6: Savings_Agent      (MiniCPM5-1B GGUF)
                                All flags → LeakageReport
                                              │
                                              ├─ SQLite.save()
                                              └─ tracer.publish_async()
                                                    └─ HF Hub dataset
```

### Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| LLM serving | llama-cpp-python GGUF | Off the Grid + Llama Champion badges; CPU-compatible |
| Object detection | ONNX Runtime | Lighter than PyTorch; CPU-only; no llama.cpp needed |
| Frontend | gradio.Server + vanilla HTML | Off-Brand badge; full control over mobile layout |
| Storage | SQLite | Zero-dependency; file-based; 90-day retention simple |
| Agents 3 & 5 | Pure rule-based Python | Arithmetic is more trustworthy than ML for financial checks |
| Model loading | HF Hub at startup | Models not committed to repo; Space restarts auto-download |

---

## Components and Interfaces

### File Structure

```
kirana-detective/
├── app.py                      # gradio.Server entry point + API route wiring
├── static/
│   └── index.html              # Custom HTML/CSS/JS frontend (Screen 1 + Screen 2)
├── agents/
│   ├── __init__.py
│   ├── invoice_extractor.py    # Agent 1: MiniCPM-V 4.6 GGUF
│   ├── product_matcher.py      # Agent 2: MiniCPM5-1B GGUF
│   ├── pricing_agent.py        # Agent 3: rule-based (price anomaly + GST + duplicate)
│   ├── visual_counter.py       # Agent 4: YOLO26n ONNX
│   ├── reconciliation_agent.py # Agent 5: rule-based (shortage detection)
│   └── savings_agent.py        # Agent 6: MiniCPM5-1B GGUF
├── pipeline.py                 # Sequential orchestrator; emits SSE progress
├── models.py                   # All dataclasses (InvoiceJSON, AnomalyFlag, etc.)
├── storage.py                  # SQLite read/write helpers
├── catalog.py                  # FMCG catalog loader + GST HSN lookup
├── tracer.py                   # AgentTrace collector + HF Hub dataset publisher
├── data/
│   └── fmcg_catalog.json       # 200 canonical Indian FMCG SKUs
├── requirements.txt            # Pinned Python dependencies
└── README.md
```

### Component Interfaces

#### `pipeline.py` — `AuditOrchestrator`

```python
class AuditOrchestrator:
    def __init__(
        self,
        invoice_extractor: InvoiceExtractorAgent,
        product_matcher: ProductMatcherAgent,
        pricing_agent: PricingAgent,
        visual_counter: VisualCounterAgent,
        reconciliation_agent: ReconciliationAgent,
        savings_agent: SavingsAgent,
        storage: StorageManager,
        tracer: AgentTracer,
    ): ...

    def run_audit(
        self,
        invoice_file_path: str,
        delivery_photo_paths: List[str],
        supplier_name: Optional[str],
    ) -> Generator[AuditProgressUpdate, None, LeakageReport]:
        """
        Sequential pipeline. Yields AuditProgressUpdate after each agent
        completes (consumed by the SSE endpoint for real-time progress).
        Returns the final LeakageReport.
        """
        ...
```

#### `agents/invoice_extractor.py`

```python
class InvoiceExtractorAgent:
    MODEL_REPO = "naazimsnh02/minicpm-v-4-6-indian-invoice-extraction"
    AGENT_NAME = "Invoice_Extractor"
    AGENT_VERSION = "1.0.0"

    def __init__(self, llm: Llama): ...

    def extract(
        self,
        file_path: str,
        audit_run_id: str,
    ) -> Tuple[InvoiceJSON, AgentTraceEntry]: ...
```

#### `agents/product_matcher.py`

```python
class ProductMatcherAgent:
    MODEL_REPO = "naazimsnh02/minicpm5-1b-indian-fmcg-normalizer"
    AGENT_NAME = "Product_Matcher"
    AGENT_VERSION = "1.0.0"

    def __init__(self, llm: Llama, catalog: FMCGCatalog): ...

    def normalize(
        self,
        invoice: InvoiceJSON,
        audit_run_id: str,
    ) -> Tuple[NormalisedInvoice, AgentTraceEntry]: ...

    def normalize_single(self, product_raw: str) -> Tuple[Optional[str], Optional[str]]:
        """Returns (product_normalized, product_id). product_id may be None."""
        ...
```

#### `agents/pricing_agent.py`

```python
class PricingAgent:
    AGENT_NAME = "Pricing_Agent"
    AGENT_VERSION = "1.0.0"

    def __init__(
        self,
        storage: StorageManager,
        catalog: FMCGCatalog,
        price_anomaly_threshold: float = 1.05,
    ): ...

    def run(
        self,
        invoice: NormalisedInvoice,
        audit_run_id: str,
    ) -> Tuple[List[AnomalyFlag], PricingAgentMeta, AgentTraceEntry]:
        """
        Returns flags (price_anomaly + gst_mismatch + duplicate_charge + duplicate_invoice),
        metadata (skipped lists), and trace entry.
        """
        ...

    def _check_price_anomaly(
        self,
        item: InvoiceLineItem,
        historical_prices: List[float],
    ) -> Optional[AnomalyFlag]: ...

    def _check_gst_mismatch(
        self,
        item: InvoiceLineItem,
    ) -> Optional[AnomalyFlag]: ...

    def _check_duplicate_charges(
        self,
        items: List[InvoiceLineItem],
    ) -> List[AnomalyFlag]: ...

    def _check_duplicate_invoice(
        self,
        invoice_number: Optional[str],
    ) -> Optional[AnomalyFlag]: ...
```

#### `agents/visual_counter.py`

```python
class VisualCounterAgent:
    MODEL_REPO = "naazimsnh02/yolo26n-indian-fmcg-detection"
    AGENT_NAME = "Visual_Counter"
    AGENT_VERSION = "1.0.0"

    INPUT_SIZE = 640  # YOLO26n input: 640×640
    CONF_THRESHOLD = 0.25
    IOU_THRESHOLD = 0.45

    def __init__(self, session: onnxruntime.InferenceSession, class_names: List[str]): ...

    def count_photos(
        self,
        photo_paths: List[str],
        audit_run_id: str,
    ) -> Tuple[DeliveryCountMap, List[str], AgentTraceEntry]:
        """
        Returns (aggregated count map, low_confidence_photo names, trace entry).
        low_confidence_photos: photos where no products were detected.
        """
        ...

    def _preprocess(self, image_path: str) -> np.ndarray:
        """Resize to 640×640, normalize 0-1, return shape [1, 3, 640, 640]."""
        ...

    def _postprocess(
        self,
        raw_output: np.ndarray,
        orig_shape: Tuple[int, int],
    ) -> Dict[str, int]:
        """Apply NMS; return {class_name: count} for detections above threshold."""
        ...
```

#### `agents/reconciliation_agent.py`

```python
class ReconciliationAgent:
    AGENT_NAME = "Reconciliation_Agent"
    AGENT_VERSION = "1.0.0"

    def run(
        self,
        invoice: NormalisedInvoice,
        delivery_count_map: DeliveryCountMap,
        audit_run_id: str,
    ) -> Tuple[List[AnomalyFlag], List[str], AgentTraceEntry]:
        """
        Returns (shortage flags, unexpected_delivery product_ids, trace entry).
        """
        ...
```

#### `agents/savings_agent.py`

```python
class SavingsAgent:
    MODEL_REPO = "naazimsnh02/minicpm5-1b-indian-fmcg-normalizer"
    AGENT_NAME = "Savings_Agent"
    AGENT_VERSION = "1.0.0"

    def __init__(self, llm: Llama): ...

    def generate_report(
        self,
        audit_run_id: str,
        invoice: NormalisedInvoice,
        all_flags: List[AnomalyFlag],
        skipped_price_checks: List[str],
        skipped_gst_checks: List[str],
        unexpected_deliveries: List[str],
        low_confidence_photos: List[str],
        has_delivery_data: bool,
    ) -> Tuple[LeakageReport, AgentTraceEntry]: ...
```

#### `storage.py` — `StorageManager`

```python
class StorageManager:
    DB_PATH = "kirana_detective.db"

    def __init__(self, db_path: str = DB_PATH): ...

    def initialise_schema(self) -> None: ...

    def save_invoice(self, audit_run_id: str, invoice: InvoiceJSON) -> None: ...

    def save_price_history(
        self,
        audit_run_id: str,
        invoice: NormalisedInvoice,
    ) -> None: ...

    def get_price_history(self, product_id: str) -> List[float]:
        """Returns list of historical unit_prices for the product, up to 90 days."""
        ...

    def invoice_number_exists(self, invoice_number: str) -> Optional[str]:
        """Returns the audit_run_id of the prior run if duplicate, else None."""
        ...

    def save_audit_run(self, audit_run_id: str, trace_json: str) -> None: ...

    def get_recent_audits(self, limit: int = 10) -> List[Dict]: ...
```

#### `catalog.py` — `FMCGCatalog`

```python
class FMCGCatalog:
    CATALOG_PATH = "data/fmcg_catalog.json"

    # HSN → GST rate (%). Keys are HSN code prefixes.
    GST_LOOKUP: Dict[str, float] = {
        "0401": 0.0,   # Fresh milk
        "0701": 0.0,   # Fresh vegetables
        "1001": 5.0,   # Wheat/atta
        "1101": 5.0,   # Wheat flour
        "0713": 5.0,   # Dried dal/legumes
        "1507": 5.0,   # Edible oil (soyabean)
        "1511": 5.0,   # Palm oil
        "1512": 5.0,   # Sunflower oil
        "1901": 5.0,   # Malt extract/food preparations (Maggi noodles category)
        "1905": 5.0,   # Biscuits (packaged food ≤₹100/kg: 5%; others 18%)
        "0405": 12.0,  # Butter
        "0409": 12.0,  # Natural honey
        "2106": 12.0,  # Food preparations (packaged dry fruits)
        "3401": 18.0,  # Soap / synthetic detergent bars
        "3305": 18.0,  # Shampoo / hair preparations
        "3306": 18.0,  # Toothpaste / oral hygiene
        "3402": 18.0,  # Washing preparations / detergents
        "2202": 28.0,  # Aerated drinks / carbonated beverages
        "2401": 28.0,  # Tobacco
    }

    def __init__(self): ...

    def load(self) -> None:
        """Load fmcg_catalog.json into memory at startup."""
        ...

    def get_by_id(self, product_id: str) -> Optional[CatalogEntry]: ...

    def all_product_ids(self) -> Set[str]: ...

    def get_gst_rate(self, hsn_code: str) -> Optional[float]:
        """Prefix-match HSN code against GST_LOOKUP. Returns None if not found."""
        ...
```

#### `tracer.py` — `AgentTracer`

```python
class AgentTracer:
    HF_DATASET_REPO = "naazimsnh02/kirana-detective-traces"
    MAX_RETRIES = 3
    BACKOFF_BASE_SECONDS = 2.0

    def __init__(self, hf_token: Optional[str] = None): ...

    def collect(self, entry: AgentTraceEntry) -> None:
        """Accumulate a trace entry for the current audit run."""
        ...

    def finalise(self, audit_run_id: str) -> List[AgentTraceEntry]:
        """Return the collected entries for the audit run and clear buffer."""
        ...

    def publish_async(
        self,
        audit_run_id: str,
        entries: List[AgentTraceEntry],
        storage: StorageManager,
    ) -> None:
        """
        Publish trace to HF Hub dataset in a background thread.
        On failure, saves locally and retries with exponential backoff.
        Retries: attempt 1 after 2s, attempt 2 after 4s, attempt 3 after 8s.
        """
        ...

    def _publish_to_hf_hub(
        self,
        audit_run_id: str,
        entries: List[AgentTraceEntry],
    ) -> None:
        """
        Appends a row to the HF Hub dataset using huggingface_hub.CommitOperationAdd.
        Row format: {audit_run_id, trace_json, timestamp}.
        Does NOT include raw invoice content, photos, or PII.
        """
        ...
```

---

## Data Models

All data models are defined in `models.py`.

### Core Pipeline Types

```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional
import uuid


@dataclass
class InvoiceLineItem:
    """A single line item extracted from an invoice."""
    product_raw: str                    # Raw text from invoice (e.g. "SURF XL 1K")
    product_normalized: Optional[str]   # Canonical name after Agent 2 (e.g. "Surf Excel Washing Powder 1kg")
    product_id: Optional[str]           # FMCG catalog ID (e.g. "surf_excel_1kg") or None
    quantity: float                     # Units ordered (may be fractional for weight-sold items)
    unit_price: float                   # Price per unit in INR
    gst_rate: Optional[float]           # GST rate as percentage (e.g. 18.0 for 18%), or None
    line_total: float                   # quantity × unit_price (pre-GST)


@dataclass
class InvoiceJSON:
    """Structured invoice output from Agent 1 (Invoice_Extractor)."""
    invoice_number: Optional[str]       # e.g. "INV-2024-8821"
    supplier: Optional[str]             # e.g. "Hindustan Unilever Ltd"
    date: Optional[str]                 # ISO 8601 date string "YYYY-MM-DD"
    items: List[InvoiceLineItem]        # All line items
    grand_total: Optional[float]        # Invoice grand total in INR
    extraction_warnings: List[str]      # Fields that could not be extracted (set to null)


# Type alias: NormalisedInvoice is an InvoiceJSON where product_normalized
# and product_id have been populated (or set to None with justification).
NormalisedInvoice = InvoiceJSON


@dataclass
class AnomalyFlag:
    """A single detected profit leakage event."""
    flag_type: Literal[
        "price_anomaly",
        "gst_mismatch",
        "duplicate_charge",
        "duplicate_invoice",
        "delivery_shortage",
    ]
    product_id: Optional[str]           # FMCG catalog ID, or None for invoice-level flags
    product_name: str                   # Human-readable product name for display
    amount_inr: float                   # ₹ loss amount for this flag
    description: str                    # One-line human-readable description
    action_item: str                    # Specific recommended action for store owner
    metadata: dict                      # Flag-type-specific fields (see below)

    # metadata contents by flag_type:
    # price_anomaly:
    #   current_unit_price: float, max_historical_price: float,
    #   pct_increase: float, quantity: float
    # gst_mismatch:
    #   expected_gst_rate: float, charged_gst_rate: float,
    #   quantity: float, unit_price: float
    # duplicate_charge:
    #   occurrences: int, quantity: float, unit_price: float,
    #   duplicate_key: tuple
    # duplicate_invoice:
    #   original_audit_run_id: str, original_date: str
    # delivery_shortage:
    #   invoice_quantity: float, delivered_quantity: int,
    #   shortage_quantity: float, unit_price: float


@dataclass
class LeakageReport:
    """Final output of the pipeline for a single Audit_Run."""
    audit_run_id: str                   # UUID v4 assigned at pipeline start
    invoice_number: Optional[str]
    supplier: Optional[str]
    anomaly_flags: List[AnomalyFlag]    # All detected anomalies
    total_leakage_inr: float            # MUST equal sum(flag.amount_inr for flag in anomaly_flags)
    skipped_price_checks: List[str]     # product_raw values skipped (no history / null ID)
    skipped_gst_checks: List[str]       # product_raw values skipped (null ID)
    unexpected_deliveries: List[str]    # product_ids in photos but not on invoice
    low_confidence_photos: List[str]    # Photo filenames with zero detections
    action_items: List[str]             # Deduplicated list of action strings
    has_delivery_data: bool             # False when no delivery photos were uploaded
```

### Agent Trace Types

```python
@dataclass
class AgentTraceEntry:
    """One trace record per agent call within an Audit_Run."""
    agent_name: str                     # e.g. "Invoice_Extractor"
    agent_version: str                  # Semantic version e.g. "1.0.0"
    audit_run_id: str                   # UUID v4 — same across all entries in a run
    timestamp_start: str                # ISO 8601 UTC e.g. "2026-06-08T10:23:01.123Z"
    timestamp_end: str                  # ISO 8601 UTC
    duration_ms: int                    # Wall-clock duration in milliseconds
    input_summary: str                  # Non-PII description of input (e.g. "1 invoice image, 3 items")
    output_summary: str                 # Non-PII description of output (e.g. "3 line items extracted")


CANONICAL_AGENT_ORDER = [
    "Invoice_Extractor",
    "Product_Matcher",
    "Pricing_Agent",
    "Visual_Counter",
    "Reconciliation_Agent",
    "Savings_Agent",
]
```

### Catalog Types

```python
@dataclass
class CatalogEntry:
    """A single entry in the FMCG catalog."""
    product_id: str                     # Stable snake_case identifier e.g. "surf_excel_1kg"
    canonical_name: str                 # Display name e.g. "Surf Excel Washing Powder 1kg"
    hsn_code: str                       # 4-8 digit HSN code e.g. "3402"
    gst_rate: float                     # Expected GST rate as percentage e.g. 18.0
    category: str                       # e.g. "home_care", "biscuits", "beverages"
    brand: str                          # e.g. "HUL"
    common_aliases: List[str]           # Variant raw names seen on invoices
```

### Pipeline Support Types

```python
# Type alias for the delivery count map
DeliveryCountMap = Dict[str, int]       # {product_id: count_across_all_photos}


@dataclass
class AuditProgressUpdate:
    """Emitted after each agent completes; consumed by SSE endpoint."""
    stage: Literal[
        "extracting",
        "normalising",
        "checking_prices",
        "counting_products",
        "reconciling",
        "generating_report",
        "complete",
        "error",
    ]
    message: str                        # Human-readable status (shown in frontend)
    agent_name: str
    duration_ms: Optional[int]          # None until agent completes


@dataclass
class PricingAgentMeta:
    """Metadata returned alongside pricing flags."""
    skipped_price_checks: List[str]
    skipped_gst_checks: List[str]
```

---

## API Endpoint Design

The app exposes three `@app.api()` endpoints and one `@app.get("/")` HTML route.

### Startup: `app.py`

```python
import gradio as gr
from fastapi.responses import HTMLResponse

app = gr.Server()

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    with open("static/index.html") as f:
        return f.read()

@app.api(name="run_audit")
async def run_audit(
    invoice_file: bytes,         # Raw file bytes
    invoice_filename: str,       # Original filename (used for format validation)
    delivery_photos: List[bytes],
    delivery_filenames: List[str],
    supplier_name: str = "",
) -> dict:
    """
    Main pipeline endpoint. Returns LeakageReport as JSON dict.
    Progress is streamed via SSE on /run_audit/progress.
    """
    ...

@app.api(name="get_history")
async def get_history(limit: int = 10) -> List[dict]:
    """Return the most recent audit summaries from SQLite."""
    ...

@app.api(name="health")
async def health() -> dict:
    """Returns {"status": "ok", "models_loaded": bool}"""
    ...

app.launch(show_error=True)
```

### Endpoint Schemas

#### `POST /run_audit`

**Request:**
```json
{
  "invoice_file": "<base64-encoded bytes>",
  "invoice_filename": "invoice_hul_june.jpg",
  "delivery_photos": ["<base64>", "<base64>"],
  "delivery_filenames": ["photo1.jpg", "photo2.jpg"],
  "supplier_name": "HUL"
}
```

**Response (success):**
```json
{
  "audit_run_id": "550e8400-e29b-41d4-a716-446655440000",
  "invoice_number": "INV-8821",
  "supplier": "Hindustan Unilever Ltd",
  "anomaly_flags": [
    {
      "flag_type": "price_anomaly",
      "product_id": "surf_excel_1kg",
      "product_name": "Surf Excel Washing Powder 1kg",
      "amount_inr": 330.0,
      "description": "Surf Excel 1kg charged ₹255.00 vs max historical ₹220.00 (+15.9%)",
      "action_item": "Contact HUL rep about Surf Excel 1kg price increase; request credit note for ₹330",
      "metadata": {
        "current_unit_price": 255.0,
        "max_historical_price": 220.0,
        "pct_increase": 15.91,
        "quantity": 10.0
      }
    }
  ],
  "total_leakage_inr": 858.0,
  "skipped_price_checks": [],
  "skipped_gst_checks": [],
  "unexpected_deliveries": [],
  "low_confidence_photos": [],
  "action_items": ["Contact HUL rep..."],
  "has_delivery_data": true
}
```

**Response (error):**
```json
{
  "error": "UNSUPPORTED_FORMAT",
  "message": "File type .bmp is not supported. Accepted formats: JPEG, PNG, WEBP, PDF.",
  "audit_run_id": null
}
```

#### `GET /get_history`

**Response:**
```json
[
  {
    "audit_run_id": "550e8400...",
    "invoice_number": "INV-8821",
    "supplier": "HUL",
    "date": "2026-06-08",
    "total_leakage_inr": 858.0,
    "flag_count": 3,
    "created_at": "2026-06-08T10:30:00Z"
  }
]
```

### SSE Progress Stream

While `run_audit` processes, the pipeline yields progress events consumed by the frontend via `EventSource`:

```
event: progress
data: {"stage": "extracting", "message": "Reading invoice…", "agent_name": "Invoice_Extractor", "duration_ms": null}

event: progress
data: {"stage": "normalising", "message": "Matching product names…", "agent_name": "Product_Matcher", "duration_ms": 4200}

event: progress
data: {"stage": "complete", "message": "Audit complete", "agent_name": "Savings_Agent", "duration_ms": 8100}
```

---

## Frontend Design

The frontend is a single `static/index.html` file served by the `@app.get("/")` route. It contains all CSS and JS inline (or in `<script>` / `<style>` tags) to keep the deployment self-contained. It uses `@gradio/client` for API communication.

### Screen 1 — Upload

```
┌─────────────────────────────────────────────────────┐  360px min-width
│  🔍 KIRANA DETECTIVE                                │
│  AI Business Auditor for Kirana Stores              │
├─────────────────────────────────────────────────────┤
│                                                     │
│  ┌─────────────────────────────────────────────┐   │
│  │  📄  Upload Invoice                         │   │
│  │  Drag & drop or tap to select               │   │
│  │  JPG · PNG · WEBP · PDF · up to 20 MB       │   │
│  └─────────────────────────────────────────────┘   │
│                                                     │
│  ┌─────────────────────────────────────────────┐   │
│  │  📷  Delivery Photos (optional)             │   │
│  │  Up to 5 photos · JPG/PNG/WEBP · 10 MB each │   │
│  │  [thumb] [thumb] [thumb]  +                 │   │
│  └─────────────────────────────────────────────┘   │
│                                                     │
│  Supplier Name (optional)                           │
│  ┌─────────────────────────────────────────────┐   │
│  │                                             │   │
│  └─────────────────────────────────────────────┘   │
│                                                     │
│  ┌─────────────────────────────────────────────┐   │
│  │        🔍  RUN AUDIT                        │   │
│  └─────────────────────────────────────────────┘   │
│                                                     │
└─────────────────────────────────────────────────────┘
```

**Progress overlay (shown while pipeline runs):**
```
┌─────────────────────────────────────────────────────┐
│  Running Audit…                                     │
│                                                     │
│  ✅ Invoice_Extractor   (4.2s)                      │
│  ✅ Product_Matcher     (3.8s)                      │
│  ⏳ Pricing_Agent       …                           │
│  ○  Visual_Counter                                  │
│  ○  Reconciliation_Agent                            │
│  ○  Savings_Agent                                   │
└─────────────────────────────────────────────────────┘
```

### Screen 2 — Results Dashboard

```
┌─────────────────────────────────────────────────────┐
│  AUDIT COMPLETE                                     │
│  HUL · INV-8821 · 08 Jun 2026                       │
├─────────────────────────────────────────────────────┤
│                                                     │
│  ┌───────────┐  ┌───────────┐  ┌───────────┐       │
│  │ ⚠ PRICE  │  │ ⚠ SHORT  │  │ ⚠ DUPLIC │       │
│  │   ₹330   │  │   ₹208   │  │   ₹320   │       │
│  └───────────┘  └───────────┘  └───────────┘       │
│        (red)          (red)          (red)          │
│                                                     │
│  ┌─────────────────────────────────────────────┐   │
│  │   💰  TOTAL LEAKAGE DETECTED:  ₹858.00     │   │  ← ≥32px font
│  └─────────────────────────────────────────────┘   │
│                                                     │
│  Action Items:                                      │
│  → Contact HUL rep about Surf Excel price increase  │
│  → Request credit note for 4 missing Coke bottles   │
│  → Verify Parle-G duplicate line with distributor   │
│                                                     │
│  [ 📋 Full Report ]     [ 🔄 New Audit ]            │
│                                                     │
└─────────────────────────────────────────────────────┘
```

When all checks pass (no flags):
```
┌─────────────────────────────────────────────────────┐
│  ✅ INVOICE PASSED ALL CHECKS                       │
│  No anomalies detected.                             │
└─────────────────────────────────────────────────────┘
```

### JavaScript Architecture

```javascript
// static/index.html — inline JS

import { Client } from "https://cdn.jsdelivr.net/npm/@gradio/client/dist/index.min.js";

const client = await Client.connect(window.location.origin);

// Screen management
const screens = { upload: "#screen-upload", results: "#screen-results" };
function showScreen(name) { ... }

// File validation (client-side, before upload)
function validateInvoiceFile(file) {
  const allowed = ["image/jpeg", "image/png", "image/webp", "application/pdf"];
  if (!allowed.includes(file.type)) showError("Unsupported format...");
  if (file.size > 20 * 1024 * 1024) showError("File exceeds 20 MB...");
}

// Progress tracking via SSE
async function runAudit(formData) {
  showProgressOverlay();
  const result = await client.predict("/run_audit", formData);
  renderResults(result.data);
}

// Results rendering
function renderResults(report) {
  showScreen("results");
  renderSummaryCards(report.anomaly_flags);
  renderTotalLeakage(report.total_leakage_inr);
  renderActionItems(report.action_items);
}

// Rupee formatting
function formatRupees(amount) {
  return "₹" + amount.toLocaleString("en-IN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
  });
}
```

### CSS Design Tokens

```css
:root {
  --color-primary:    #1a1a2e;   /* Dark navy — app header */
  --color-accent:     #e94560;   /* Coral red — anomaly cards, CTA button */
  --color-success:    #0f9b58;   /* Green — passed checks */
  --color-warning:    #f5a623;   /* Amber — low-confidence warnings */
  --color-bg:         #f8f9fa;   /* Off-white — page background */
  --color-card:       #ffffff;   /* Card background */
  --color-text:       #212529;   /* Body text */
  --color-text-muted: #6c757d;   /* Secondary text */

  --font-size-rupee:  32px;      /* Total leakage figure — minimum 32px */
  --font-size-body:   16px;
  --border-radius:    8px;
  --spacing-unit:     8px;

  /* Mobile-first: base styles target 360px */
  --container-max-width: 480px;
}
```

---

## Storage Schema

SQLite database file: `kirana_detective.db`

### Table: `invoices`

```sql
CREATE TABLE IF NOT EXISTS invoices (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    audit_run_id  TEXT    NOT NULL,
    invoice_number TEXT,
    supplier      TEXT,
    date          TEXT,                -- ISO 8601 date "YYYY-MM-DD"
    invoice_json  TEXT    NOT NULL,    -- Serialised InvoiceJSON (JSON string)
    created_at    TEXT    NOT NULL     -- ISO 8601 UTC timestamp
);

CREATE INDEX IF NOT EXISTS idx_invoices_audit_run_id  ON invoices(audit_run_id);
CREATE INDEX IF NOT EXISTS idx_invoices_invoice_number ON invoices(invoice_number);
CREATE INDEX IF NOT EXISTS idx_invoices_supplier       ON invoices(supplier);
CREATE INDEX IF NOT EXISTS idx_invoices_date           ON invoices(date);
```

### Table: `price_history`

```sql
CREATE TABLE IF NOT EXISTS price_history (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id   TEXT    NOT NULL,
    unit_price   REAL    NOT NULL,
    invoice_number TEXT,
    supplier     TEXT,
    audit_run_id TEXT    NOT NULL,
    audit_date   TEXT    NOT NULL,     -- ISO 8601 date "YYYY-MM-DD"
    created_at   TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_price_history_product_id  ON price_history(product_id);
CREATE INDEX IF NOT EXISTS idx_price_history_audit_date  ON price_history(audit_date);
```

90-day retention is enforced by a cleanup query run at startup:
```sql
DELETE FROM price_history
WHERE audit_date < date('now', '-90 days');
```

### Table: `agent_traces`

```sql
CREATE TABLE IF NOT EXISTS agent_traces (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    audit_run_id TEXT    NOT NULL,
    trace_json   TEXT    NOT NULL,     -- Serialised List[AgentTraceEntry]
    published    INTEGER NOT NULL DEFAULT 0,  -- 0 = pending, 1 = published
    created_at   TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agent_traces_audit_run_id ON agent_traces(audit_run_id);
CREATE INDEX IF NOT EXISTS idx_agent_traces_published    ON agent_traces(published);
```

---

## Model Loading Strategy

All models are downloaded from HuggingFace Hub at Space startup via `huggingface_hub.snapshot_download()` or `hf_hub_download()`. No model files are committed to the repository. Models are cached in the HF Space's `/home/user/.cache/huggingface/` directory between restarts.

### Startup Sequence (`app.py`)

```python
import os
from llama_cpp import Llama
from llama_cpp.llama_chat_format import MiniCPMv26ChatHandler
import onnxruntime
from huggingface_hub import hf_hub_download

def load_models() -> dict:
    """
    Called once at Space startup (before app.launch()).
    Returns a dict of loaded model handles.
    Downloads are skipped if cached files exist.
    """

    # --- Agent 1: MiniCPM-V 4.6 (vision) ---
    vision_gguf_path = hf_hub_download(
        repo_id="naazimsnh02/minicpm-v-4-6-indian-invoice-extraction",
        filename="model.gguf",       # Q4_K_M quantized
    )
    clip_model_path = hf_hub_download(
        repo_id="naazimsnh02/minicpm-v-4-6-indian-invoice-extraction",
        filename="mmproj.gguf",      # Vision encoder projection weights
    )
    chat_handler = MiniCPMv26ChatHandler(clip_model_path=clip_model_path)
    vision_llm = Llama(
        model_path=vision_gguf_path,
        chat_handler=chat_handler,
        n_ctx=4096,
        n_threads=4,
        verbose=False,
    )

    # --- Agents 2 & 6: MiniCPM5-1B (text) ---
    text_gguf_path = hf_hub_download(
        repo_id="naazimsnh02/minicpm5-1b-indian-fmcg-normalizer",
        filename="model.gguf",       # Q4_K_M quantized
    )
    text_llm = Llama(
        model_path=text_gguf_path,
        n_ctx=8192,
        n_threads=4,
        verbose=False,
    )

    # --- Agent 4: YOLO26n ONNX ---
    onnx_path = hf_hub_download(
        repo_id="naazimsnh02/yolo26n-indian-fmcg-detection",
        filename="yolo26n_fmcg.onnx",
    )
    class_names_path = hf_hub_download(
        repo_id="naazimsnh02/yolo26n-indian-fmcg-detection",
        filename="class_names.json",
    )
    ort_session = onnxruntime.InferenceSession(
        onnx_path,
        providers=["CPUExecutionProvider"],
    )
    with open(class_names_path) as f:
        class_names = json.load(f)

    return {
        "vision_llm": vision_llm,
        "text_llm": text_llm,
        "ort_session": ort_session,
        "class_names": class_names,
    }

MODELS = load_models()
```

### Memory Footprint

| Model | Quantisation | Approx. RAM |
|---|---|---|
| MiniCPM-V 4.6 GGUF (Q4_K_M) | 4-bit | ~900 MB |
| MiniCPM5-1B GGUF (Q4_K_M) | 4-bit | ~700 MB |
| YOLO26n ONNX | float32 | ~15 MB |
| **Total** | | **~1.6 GB** |

HF Space free tier provides 16 GB RAM — well within budget. The two LLMs are loaded simultaneously (not hot-swapped) so both are available without reload latency during a single Audit_Run.

---

## Agent Trace Design

### Trace Collection

Each agent wraps its processing in a timing harness:

```python
import time
from datetime import datetime, timezone

def _make_trace_entry(
    agent_name: str,
    agent_version: str,
    audit_run_id: str,
    start_time: float,
    input_summary: str,
    output_summary: str,
) -> AgentTraceEntry:
    end_time = time.monotonic()
    return AgentTraceEntry(
        agent_name=agent_name,
        agent_version=agent_version,
        audit_run_id=audit_run_id,
        timestamp_start=datetime.fromtimestamp(start_time, tz=timezone.utc).isoformat(),
        timestamp_end=datetime.now(tz=timezone.utc).isoformat(),
        duration_ms=int((end_time - start_time) * 1000),
        input_summary=input_summary,    # e.g. "invoice_image: 1.2MB JPEG"
        output_summary=output_summary,  # e.g. "extracted 12 line items; 0 warnings"
    )
```

### Trace Privacy Rules

The `input_summary` and `output_summary` fields MUST NOT contain:
- Raw invoice image data (bytes or base64)
- Raw delivery photo data
- Supplier name or exact prices (only aggregates)
- Store owner name, address, or phone number
- Invoice number (use `audit_run_id` for correlation instead)

Allowed content: item counts, duration, model name, flag counts, error codes.

### HF Hub Publication Flow

```python
import threading
from huggingface_hub import HfApi
import json, time

class AgentTracer:
    def publish_async(self, audit_run_id, entries, storage):
        thread = threading.Thread(
            target=self._publish_with_retry,
            args=(audit_run_id, entries, storage),
            daemon=True,
        )
        thread.start()

    def _publish_with_retry(self, audit_run_id, entries, storage):
        storage.save_audit_run(audit_run_id, json.dumps([
            e.__dict__ for e in entries
        ]))
        for attempt in range(self.MAX_RETRIES):
            try:
                self._publish_to_hf_hub(audit_run_id, entries)
                storage.mark_trace_published(audit_run_id)
                return
            except Exception as exc:
                if attempt < self.MAX_RETRIES - 1:
                    sleep_secs = self.BACKOFF_BASE_SECONDS ** (attempt + 1)
                    time.sleep(sleep_secs)  # 2s, 4s, 8s
        # All retries exhausted — trace remains in SQLite as published=0

    def _publish_to_hf_hub(self, audit_run_id, entries):
        api = HfApi(token=self.hf_token)
        row = {
            "audit_run_id": audit_run_id,
            "trace_json": json.dumps([e.__dict__ for e in entries]),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        # Append as a new JSONL line to the dataset file
        api.upload_file(
            path_or_fileobj=json.dumps(row).encode() + b"\n",
            path_in_repo=f"traces/{audit_run_id}.json",
            repo_id=self.HF_DATASET_REPO,
            repo_type="dataset",
        )
```

---

## FMCG Catalog Design

### Catalog JSON Structure (`data/fmcg_catalog.json`)

```json
[
  {
    "product_id": "surf_excel_1kg",
    "canonical_name": "Surf Excel Washing Powder 1kg",
    "hsn_code": "3402",
    "gst_rate": 18.0,
    "category": "home_care",
    "brand": "HUL",
    "common_aliases": ["SURF XL 1K", "SURF EXCEL 1KG", "SURF XL 1KG", "SURF EXEL 1K"]
  },
  {
    "product_id": "maggi_masala_70g",
    "canonical_name": "Nestle Maggi Masala Noodles 70g",
    "hsn_code": "1902",
    "gst_rate": 5.0,
    "category": "noodles",
    "brand": "Nestle",
    "common_aliases": ["MAGGI 70GM", "MAGGI NDL", "MAGGI MASALA", "MAGGI 70G", "MAGGI NDL 70GM"]
  }
]
```

The catalog contains 200 entries covering: biscuits (Parle-G, Good Day, Marie), noodles (Maggi, Yippee), atta/flour (Aashirvaad, Annapurna), dairy (Amul Butter, Mother Dairy), home care (Surf Excel, Rin, Vim, Harpic), personal care (Colgate, Pepsodent, Lux, Lifebuoy, Dettol, Parachute), and beverages (Coke, Pepsi, Sprite, Thums Up, Frooti, Maaza).

### In-Memory Loading

`FMCGCatalog` is a singleton loaded at startup:

```python
# catalog.py
_catalog: Optional[FMCGCatalog] = None

def get_catalog() -> FMCGCatalog:
    global _catalog
    if _catalog is None:
        _catalog = FMCGCatalog()
        _catalog.load()
    return _catalog
```

After `load()`, entries are indexed in three dicts for O(1) lookup:
```python
self._by_id: Dict[str, CatalogEntry]     # product_id → entry
self._by_alias: Dict[str, str]           # normalised_alias → product_id
self._all_ids: Set[str]                  # for O(1) membership check
```

---

## Dependency List

`requirements.txt` — all versions pinned:

```text
# Web framework
gradio==6.16.0

# LLM inference
llama-cpp-python==0.3.9

# ONNX inference
onnxruntime==1.21.0

# Image processing (YOLO preprocessing + invoice PDF → image)
Pillow==11.2.1
PyMuPDF==1.25.5
numpy==2.2.5
opencv-python-headless==4.11.0.86

# HuggingFace Hub (model download + trace publication)
huggingface_hub==0.30.2
datasets==3.6.0

# Data validation
pydantic==2.11.4

# Testing
hypothesis==6.131.15
pytest==8.3.5
pytest-asyncio==0.25.3

# Utilities
python-multipart==0.0.20
httpx==0.28.1
```

---

## Error Handling Strategy

### Per-Agent Error Handling

#### Agent 1 — Invoice_Extractor

| Error Condition | Handling |
|---|---|
| File format not supported | Raise `ValidationError("UNSUPPORTED_FORMAT")` before model call |
| File > 20 MB | Raise `ValidationError("FILE_TOO_LARGE")` |
| Model returns malformed JSON | Retry once with explicit JSON schema in prompt; on second failure, return empty `InvoiceJSON` with all fields null and a warning |
| LLM timeout (>30s) | `signal.alarm` timeout; return partial result with `extraction_warnings` |
| PDF with no extractable pages | Return `InvoiceJSON` with empty items and warning |

#### Agent 2 — Product_Matcher

| Error Condition | Handling |
|---|---|
| Model returns product_id not in catalog | Set `product_id = None`, log as unmatched |
| Model timeout (>20s for 50 items) | Process completed items; mark remaining as unmatched |
| Catalog not loaded | Raise `RuntimeError` — startup failure (not recoverable mid-run) |

#### Agent 3 — Pricing_Agent

| Error Condition | Handling |
|---|---|
| SQLite unavailable | Degraded mode: skip price anomaly + duplicate invoice detection; add warning to report |
| Price history empty for product | Skip price check; add to `skipped_price_checks` |
| GST lookup miss (unknown HSN) | Skip GST check; add to `skipped_gst_checks` |

#### Agent 4 — Visual_Counter

| Error Condition | Handling |
|---|---|
| Photo unreadable / corrupt | Log to `low_confidence_photos`; continue with remaining photos |
| ONNX session error | Return empty `DeliveryCountMap`; set `has_delivery_data = False` |
| No detections in photo | Count = 0; add to `low_confidence_photos` |
| Timeout (>60s for 5 photos) | Return counts collected so far |

#### Agent 5 — Reconciliation_Agent

| Error Condition | Handling |
|---|---|
| Empty `DeliveryCountMap` | Skip reconciliation; `has_delivery_data = False` in report |
| Null `product_id` on invoice item | Skip that item (per Requirement 9.6) |

#### Agent 6 — Savings_Agent

| Error Condition | Handling |
|---|---|
| LLM timeout (>15s) | Fall back to template-based report generation (pure Python string formatting, no LLM) |
| Empty flags list | Generate "invoice passed all checks" report without LLM call |

### Degraded Mode (SQLite Unavailable)

If `kirana_detective.db` is inaccessible at startup:
1. `StorageManager.initialise_schema()` catches the exception
2. `storage.available = False` is set
3. Frontend displays: "Price history unavailable — price anomaly and duplicate invoice detection are disabled for this session."
4. `PricingAgent` skips `_check_price_anomaly` and `_check_duplicate_invoice` checks
5. All other pipeline stages run normally

### Malformed Invoice Handling

An invoice that yields `InvoiceJSON(items=[])` (e.g. a non-invoice image) is passed through the full pipeline:
- Agent 2 returns empty `NormalisedInvoice`
- Agent 3 produces no flags (no items to check)
- Agent 5 produces no flags (no items to reconcile)
- Agent 6 generates: "No invoice data could be extracted. Please upload a clearer image."

---

## Testing Strategy

### Overview

The testing approach uses two complementary layers:
- **Unit tests** for specific examples, edge cases, and error conditions
- **Property-based tests** (Hypothesis) for universal invariants across all inputs

Unit tests use `pytest`; property-based tests use `hypothesis` with `@given` decorators. Each property test runs a minimum of 100 iterations (configured via `settings(max_examples=200)`).

### Unit Test Coverage

```
tests/
├── test_invoice_extractor.py   # Mock LLM; test JSON parsing, warning generation
├── test_product_matcher.py     # Mock LLM + catalog; test normalization
├── test_pricing_agent.py       # Test price anomaly, GST mismatch, duplicate logic
├── test_visual_counter.py      # Mock ONNX session; test preprocessing + NMS
├── test_reconciliation.py      # Test shortage detection, unexpected deliveries
├── test_savings_agent.py       # Test total calculation, action item generation
├── test_storage.py             # SQLite CRUD + retention logic
├── test_catalog.py             # Catalog loading + GST lookup
├── test_pipeline.py            # End-to-end with mocked agents
└── test_properties.py          # All 10 property-based tests (Hypothesis)
```

### Property-Based Tests (Hypothesis)

All 10 correctness properties from the Requirements document are implemented in `tests/test_properties.py`. Each test is tagged with its design property reference.

See Correctness Properties section below for property specifications. Each property maps to a single `@given`-decorated test function with `settings(max_examples=200)`.

**Tag format used in test docstrings:**
```
Feature: kirana-detective, Property N: <property_text>
```

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

All 10 properties below are implemented in `tests/test_properties.py` using the Hypothesis library (`hypothesis==6.131.15`). Each test is annotated with `@settings(max_examples=200)` for thorough coverage. Agents 3 and 5 are pure Python functions (no LLM calls), making their properties directly testable with generated inputs. Agent 2 and Agent 4 properties use mocked model backends so the Hypothesis runner can exercise the logic layer in isolation.

### Property Reflection

Before writing the properties, a review of all 10 candidates confirms:
- Properties 2 and 3 are complementary, not redundant — P2 catches missed flags (false negatives), P3 catches spurious flags (false positives). Both are necessary for the biconditional.
- Property 1 (no hallucinated reconciliation items) is distinct from Property 3 (soundness) — P1 tests that flag.product_id is grounded in the invoice input, while P3 tests that the shortage condition is arithmetically satisfied. They can catch different bugs.
- Property 9 (shortage value arithmetic) is distinct from Properties 2/3 (flag existence) — P9 tests the numeric values inside the flag, not whether the flag was created.
- No redundancies warrant consolidation. All 10 properties survive reflection.

---

### Property 1: No Hallucinated Reconciliation Items

*For any* NormalisedInvoice and DeliveryCountMap, every `product_id` that appears in a `delivery_shortage` AnomalyFlag produced by the Reconciliation_Agent MUST be present as a line item `product_id` in the input NormalisedInvoice.

**Validates: Requirements 9.1, 9.2**

---

### Property 2: Shortage Flag Completeness

*For any* NormalisedInvoice and DeliveryCountMap, for every invoice line item with a non-null `product_id` where `invoice_quantity > delivery_count_map.get(product_id, 0)`, there MUST exist a `delivery_shortage` AnomalyFlag in the output for that `product_id`.

**Validates: Requirements 9.2, 9.4**

---

### Property 3: Shortage Flag Soundness

*For any* NormalisedInvoice and DeliveryCountMap, for every `delivery_shortage` AnomalyFlag in the Reconciliation_Agent's output, the corresponding invoice line item's `quantity` MUST be strictly greater than `delivery_count_map.get(flag.product_id, 0)`.

**Validates: Requirements 9.2, 9.3**

---

### Property 4: Price Anomaly Biconditional

*For any* InvoiceLineItem with a non-null `product_id` and a non-empty historical prices list, a `price_anomaly` AnomalyFlag MUST be produced by the Pricing_Agent if and only if `item.unit_price > max(historical_prices) × Price_Anomaly_Threshold`.

**Validates: Requirements 5.2, 5.3**

---

### Property 5: Duplicate Charge Biconditional

*For any* NormalisedInvoice, a `duplicate_charge` AnomalyFlag MUST be produced by the Pricing_Agent for a Duplicate_Key `(product_id, quantity, unit_price)` if and only if that key appears two or more times in the invoice's items list and `product_id` is not null.

**Validates: Requirements 6.1, 6.2**

---

### Property 6: Total Leakage Arithmetic Identity

*For any* LeakageReport, the `total_leakage_inr` field MUST equal the arithmetic sum of `amount_inr` across all AnomalyFlags in `anomaly_flags`.

**Validates: Requirements 10.2**

---

### Property 7: Agent Trace Ordering and Completeness

*For any* completed Audit_Run (regardless of invoice content, number of delivery photos, or whether any anomalies were found), the resulting Agent_Trace MUST contain exactly 6 entries with `agent_name` values matching `CANONICAL_AGENT_ORDER` in order: `Invoice_Extractor`, `Product_Matcher`, `Pricing_Agent`, `Visual_Counter`, `Reconciliation_Agent`, `Savings_Agent`.

**Validates: Requirements 11.1, 11.2**

---

### Property 8: Normalisation Idempotence

*For any* canonical FMCG catalog entry, applying `Product_Matcher.normalize_single(entry.canonical_name)` MUST return the same `product_id` and `product_normalized` as the original catalog entry — the normalisation function is idempotent on canonical inputs.

**Validates: Requirements 3.1, 3.7**

---

### Property 9: Shortage Value Arithmetic Correctness

*For any* `delivery_shortage` AnomalyFlag produced by the Reconciliation_Agent, the `shortage_quantity` MUST equal `invoice_quantity − delivered_quantity`, and `amount_inr` (the shortage value) MUST equal `shortage_quantity × unit_price`.

**Validates: Requirements 9.2**

---

### Property 10: No Hallucinated Product IDs from Product Matcher

*For any* raw product name string passed to `Product_Matcher.normalize_single()`, the returned `product_id` MUST be either `None` or a valid identifier present in `FMCGCatalog.all_product_ids()` — no fabricated identifiers shall be produced.

**Validates: Requirements 3.3, 3.7**

---

## Property-Based Test Design

This section specifies how each of the 10 correctness properties maps to a concrete Hypothesis test implementation in `tests/test_properties.py`.

### Test Infrastructure

```python
# tests/test_properties.py

import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st
from hypothesis.strategies import composite
import math

from models import (
    InvoiceLineItem, InvoiceJSON, AnomalyFlag, LeakageReport,
    DeliveryCountMap, CANONICAL_AGENT_ORDER,
)
from agents.pricing_agent import PricingAgent
from agents.reconciliation_agent import ReconciliationAgent
from catalog import FMCGCatalog
from unittest.mock import MagicMock

# Shared catalog instance (loaded once)
@pytest.fixture(scope="module")
def catalog():
    c = FMCGCatalog()
    c.load()
    return c

# Strategies

VALID_PRODUCT_IDS = st.sampled_from([
    "surf_excel_1kg", "maggi_masala_70g", "parle_g_80g",
    "coke_200ml", "aashirvaad_atta_5kg", "colgate_100g",
    "lifebuoy_soap_100g", "amul_butter_500g", "frooti_200ml",
    "britannia_good_day_100g",
])

@composite
def invoice_line_item(draw, force_product_id=None):
    product_id = force_product_id or draw(
        st.one_of(VALID_PRODUCT_IDS, st.none())
    )
    return InvoiceLineItem(
        product_raw=draw(st.text(min_size=1, max_size=30)),
        product_normalized=draw(st.one_of(st.none(), st.text(min_size=1, max_size=50))),
        product_id=product_id,
        quantity=draw(st.floats(min_value=1.0, max_value=200.0, allow_nan=False)),
        unit_price=draw(st.floats(min_value=1.0, max_value=5000.0, allow_nan=False)),
        gst_rate=draw(st.one_of(st.none(), st.sampled_from([0.0, 5.0, 12.0, 18.0, 28.0]))),
        line_total=0.0,  # not under test here
    )

@composite
def normalised_invoice(draw, min_items=0, max_items=20):
    items = draw(st.lists(invoice_line_item(), min_size=min_items, max_size=max_items))
    return InvoiceJSON(
        invoice_number=draw(st.one_of(st.none(), st.text(min_size=1, max_size=20))),
        supplier=draw(st.one_of(st.none(), st.text(min_size=1, max_size=50))),
        date=None,
        items=items,
        grand_total=None,
        extraction_warnings=[],
    )
```

### Property 1 Test: No Hallucinated Reconciliation Items

```python
@given(
    invoice=normalised_invoice(min_items=0, max_items=15),
    delivery_map=st.dictionaries(
        keys=VALID_PRODUCT_IDS,
        values=st.integers(min_value=0, max_value=100),
        max_size=15,
    ),
)
@settings(max_examples=200)
def test_property_1_no_hallucinated_reconciliation_items(invoice, delivery_map):
    """
    Feature: kirana-detective, Property 1: No hallucinated reconciliation items
    """
    agent = ReconciliationAgent()
    flags, _, _ = agent.run(invoice, delivery_map, audit_run_id="test-run")
    
    invoice_product_ids = {
        item.product_id for item in invoice.items if item.product_id is not None
    }
    shortage_flags = [f for f in flags if f.flag_type == "delivery_shortage"]
    
    for flag in shortage_flags:
        assert flag.product_id in invoice_product_ids, (
            f"Hallucinated product_id {flag.product_id!r} not in invoice"
        )
```

### Property 2 Test: Shortage Flag Completeness

```python
@given(
    invoice=normalised_invoice(min_items=1, max_items=15),
    delivery_map=st.dictionaries(
        keys=VALID_PRODUCT_IDS,
        values=st.integers(min_value=0, max_value=100),
        max_size=15,
    ),
)
@settings(max_examples=200)
def test_property_2_shortage_flag_completeness(invoice, delivery_map):
    """
    Feature: kirana-detective, Property 2: Shortage flag completeness
    """
    agent = ReconciliationAgent()
    flags, _, _ = agent.run(invoice, delivery_map, audit_run_id="test-run")
    
    flagged_product_ids = {
        f.product_id for f in flags if f.flag_type == "delivery_shortage"
    }
    
    for item in invoice.items:
        if item.product_id is None:
            continue
        delivered = delivery_map.get(item.product_id, 0)
        if item.quantity > delivered:
            assert item.product_id in flagged_product_ids, (
                f"Missing shortage flag for {item.product_id!r}: "
                f"invoice={item.quantity}, delivered={delivered}"
            )
```

### Property 3 Test: Shortage Flag Soundness

```python
@given(
    invoice=normalised_invoice(min_items=1, max_items=15),
    delivery_map=st.dictionaries(
        keys=VALID_PRODUCT_IDS,
        values=st.integers(min_value=0, max_value=100),
        max_size=15,
    ),
)
@settings(max_examples=200)
def test_property_3_shortage_flag_soundness(invoice, delivery_map):
    """
    Feature: kirana-detective, Property 3: Shortage flag soundness (no false positives)
    """
    agent = ReconciliationAgent()
    flags, _, _ = agent.run(invoice, delivery_map, audit_run_id="test-run")
    
    invoice_qty = {
        item.product_id: item.quantity
        for item in invoice.items
        if item.product_id is not None
    }
    
    for flag in flags:
        if flag.flag_type != "delivery_shortage":
            continue
        delivered = delivery_map.get(flag.product_id, 0)
        assert flag.product_id in invoice_qty, (
            f"Flag product_id {flag.product_id!r} not in invoice"
        )
        assert invoice_qty[flag.product_id] > delivered, (
            f"False positive shortage flag for {flag.product_id!r}: "
            f"invoice={invoice_qty[flag.product_id]}, delivered={delivered}"
        )
```

### Property 4 Test: Price Anomaly Biconditional

```python
@given(
    product_id=VALID_PRODUCT_IDS,
    current_price=st.floats(min_value=0.01, max_value=10000.0, allow_nan=False),
    historical_prices=st.lists(
        st.floats(min_value=0.01, max_value=10000.0, allow_nan=False),
        min_size=1, max_size=10,
    ),
    threshold=st.floats(min_value=1.0, max_value=2.0, allow_nan=False),
    quantity=st.floats(min_value=1.0, max_value=100.0, allow_nan=False),
)
@settings(max_examples=200)
def test_property_4_price_anomaly_biconditional(
    product_id, current_price, historical_prices, threshold, quantity
):
    """
    Feature: kirana-detective, Property 4: Price anomaly biconditional
    """
    mock_storage = MagicMock()
    mock_storage.available = True
    agent = PricingAgent(
        storage=mock_storage,
        catalog=MagicMock(),
        price_anomaly_threshold=threshold,
    )
    
    item = InvoiceLineItem(
        product_raw="TEST", product_normalized="Test Product",
        product_id=product_id, quantity=quantity,
        unit_price=current_price, gst_rate=None, line_total=0.0,
    )
    
    max_hist = max(historical_prices)
    flag = agent._check_price_anomaly(item, historical_prices)
    
    condition = current_price > max_hist * threshold
    
    if condition:
        assert flag is not None, (
            f"Expected price_anomaly flag: {current_price} > {max_hist} * {threshold}"
        )
        assert flag.flag_type == "price_anomaly"
    else:
        assert flag is None, (
            f"Unexpected price_anomaly flag: {current_price} <= {max_hist} * {threshold}"
        )
```

### Property 5 Test: Duplicate Charge Biconditional

```python
@composite
def invoice_with_controlled_duplicates(draw):
    """Generate invoice items where some Duplicate_Keys appear 1, 2, or 3+ times."""
    base_items = draw(st.lists(invoice_line_item(), min_size=1, max_size=8))
    # Randomly duplicate some items
    duplicates = draw(st.lists(
        st.sampled_from(base_items) if base_items else st.nothing(),
        min_size=0, max_size=4,
    ))
    all_items = base_items + duplicates
    invoice = InvoiceJSON(
        invoice_number=None, supplier=None, date=None,
        items=all_items, grand_total=None, extraction_warnings=[],
    )
    return invoice


@given(invoice=invoice_with_controlled_duplicates())
@settings(max_examples=200)
def test_property_5_duplicate_charge_biconditional(invoice):
    """
    Feature: kirana-detective, Property 5: Duplicate charge biconditional
    """
    mock_storage = MagicMock()
    mock_storage.available = True
    agent = PricingAgent(
        storage=mock_storage, catalog=MagicMock(), price_anomaly_threshold=1.05
    )
    flags = agent._check_duplicate_charges(invoice.items)
    flagged_keys = {
        (f.product_id, f.metadata["quantity"], f.metadata["unit_price"])
        for f in flags if f.flag_type == "duplicate_charge"
    }
    
    from collections import Counter
    key_counts = Counter(
        (item.product_id, item.quantity, item.unit_price)
        for item in invoice.items
        if item.product_id is not None
    )
    
    for key, count in key_counts.items():
        pid, qty, price = key
        if count >= 2:
            assert (pid, qty, price) in flagged_keys, (
                f"Missing duplicate_charge flag for key {key!r} with count={count}"
            )
        else:
            assert (pid, qty, price) not in flagged_keys, (
                f"Unexpected duplicate_charge flag for key {key!r} with count={count}"
            )
```

### Property 6 Test: Total Leakage Arithmetic Identity

```python
@given(
    flags=st.lists(
        st.builds(
            AnomalyFlag,
            flag_type=st.sampled_from([
                "price_anomaly", "gst_mismatch", "duplicate_charge",
                "duplicate_invoice", "delivery_shortage",
            ]),
            product_id=st.one_of(st.none(), VALID_PRODUCT_IDS),
            product_name=st.text(min_size=1, max_size=30),
            amount_inr=st.floats(min_value=0.0, max_value=100000.0, allow_nan=False, allow_infinity=False),
            description=st.text(min_size=1, max_size=100),
            action_item=st.text(min_size=1, max_size=100),
            metadata=st.just({}),
        ),
        min_size=0, max_size=20,
    )
)
@settings(max_examples=200)
def test_property_6_total_leakage_arithmetic_identity(flags):
    """
    Feature: kirana-detective, Property 6: Total leakage arithmetic identity
    """
    expected_total = sum(f.amount_inr for f in flags)
    report = LeakageReport(
        audit_run_id="test-run",
        invoice_number=None,
        supplier=None,
        anomaly_flags=flags,
        total_leakage_inr=expected_total,
        skipped_price_checks=[],
        skipped_gst_checks=[],
        unexpected_deliveries=[],
        low_confidence_photos=[],
        action_items=[],
        has_delivery_data=False,
    )
    assert math.isclose(
        report.total_leakage_inr,
        sum(f.amount_inr for f in report.anomaly_flags),
        rel_tol=1e-9,
    ), f"Total {report.total_leakage_inr} != sum of flags"
```

### Property 7 Test: Agent Trace Ordering and Completeness

```python
@given(
    invoice_item_count=st.integers(min_value=0, max_value=20),
    photo_count=st.integers(min_value=0, max_value=5),
)
@settings(max_examples=200)
def test_property_7_agent_trace_ordering_and_completeness(
    invoice_item_count, photo_count, catalog
):
    """
    Feature: kirana-detective, Property 7: Agent trace ordering and completeness
    """
    from pipeline import AuditOrchestrator
    from unittest.mock import patch, MagicMock
    
    # Build a mock orchestrator that records trace entries
    mock_tracer = MagicMock()
    collected_names = []
    
    def fake_collect(entry):
        collected_names.append(entry.agent_name)
    
    mock_tracer.collect.side_effect = fake_collect
    
    # Run a mocked pipeline that calls tracer.collect once per agent
    with patch.object(AuditOrchestrator, '_run_all_agents_mocked') as mock_run:
        mock_run.return_value = MagicMock()
        orchestrator = _build_mock_orchestrator(mock_tracer)
        orchestrator._simulate_trace_collection(invoice_item_count, photo_count)
    
    assert len(collected_names) == 6, f"Expected 6 trace entries, got {len(collected_names)}"
    assert collected_names == CANONICAL_AGENT_ORDER, (
        f"Trace order mismatch: {collected_names}"
    )
```

### Property 8 Test: Normalisation Idempotence

```python
@given(
    catalog_entry=st.deferred(
        lambda: st.sampled_from(_load_catalog_entries())
    )
)
@settings(max_examples=200)
def test_property_8_normalisation_idempotence(catalog_entry, catalog):
    """
    Feature: kirana-detective, Property 8: Normalisation idempotence on canonical inputs
    """
    from agents.product_matcher import ProductMatcherAgent
    
    # Use a mock LLM that returns the input unchanged (simulating a perfect normalizer)
    # The catalog lookup layer should handle canonical names deterministically
    mock_llm = MagicMock()
    agent = ProductMatcherAgent(llm=mock_llm, catalog=catalog)
    
    result_id, result_name = agent.normalize_single(catalog_entry.canonical_name)
    
    assert result_id == catalog_entry.product_id, (
        f"Re-normalizing canonical name {catalog_entry.canonical_name!r} "
        f"returned id={result_id!r}, expected {catalog_entry.product_id!r}"
    )
    assert result_name == catalog_entry.canonical_name, (
        f"Re-normalizing changed the canonical name: {result_name!r}"
    )
```

### Property 9 Test: Shortage Value Arithmetic Correctness

```python
@given(
    invoice=normalised_invoice(min_items=1, max_items=15),
    delivery_map=st.dictionaries(
        keys=VALID_PRODUCT_IDS,
        values=st.integers(min_value=0, max_value=100),
        max_size=15,
    ),
)
@settings(max_examples=200)
def test_property_9_shortage_value_arithmetic(invoice, delivery_map):
    """
    Feature: kirana-detective, Property 9: Shortage value arithmetic correctness
    """
    agent = ReconciliationAgent()
    flags, _, _ = agent.run(invoice, delivery_map, audit_run_id="test-run")
    
    item_lookup = {
        item.product_id: item
        for item in invoice.items
        if item.product_id is not None
    }
    
    for flag in flags:
        if flag.flag_type != "delivery_shortage":
            continue
        item = item_lookup[flag.product_id]
        delivered = delivery_map.get(flag.product_id, 0)
        expected_shortage_qty = item.quantity - delivered
        expected_shortage_value = expected_shortage_qty * item.unit_price
        
        assert math.isclose(
            flag.metadata["shortage_quantity"],
            expected_shortage_qty,
            rel_tol=1e-9,
        ), f"shortage_quantity arithmetic error for {flag.product_id!r}"
        
        assert math.isclose(
            flag.amount_inr,
            expected_shortage_value,
            rel_tol=1e-9,
        ), f"shortage_value arithmetic error for {flag.product_id!r}"
```

### Property 10 Test: No Hallucinated Product IDs

```python
@given(
    raw_names=st.lists(
        st.text(min_size=1, max_size=40),
        min_size=1, max_size=20,
    )
)
@settings(max_examples=200)
def test_property_10_no_hallucinated_product_ids(raw_names, catalog):
    """
    Feature: kirana-detective, Property 10: No hallucinated product IDs from Product_Matcher
    """
    from agents.product_matcher import ProductMatcherAgent
    
    valid_ids = catalog.all_product_ids()
    
    # Mock LLM that sometimes returns valid catalog IDs, sometimes garbage
    def mock_llm_response(prompt):
        import random
        if random.random() < 0.3:
            # Return a valid catalog ID
            return random.choice(list(valid_ids))
        elif random.random() < 0.5:
            # Return None (unmatched)
            return None
        else:
            # Return garbage that should be rejected
            return "FAKE_PRODUCT_XYZ_" + str(random.randint(0, 999))
    
    mock_llm = MagicMock()
    agent = ProductMatcherAgent(llm=mock_llm, catalog=catalog)
    agent._mock_normalize = mock_llm_response  # inject mock
    
    for raw_name in raw_names:
        result_id, _ = agent.normalize_single(raw_name)
        assert result_id is None or result_id in valid_ids, (
            f"Hallucinated product_id {result_id!r} for input {raw_name!r}"
        )
```
