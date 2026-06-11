# Implementation Plan: Kirana Detective AI

## Overview

Sequential implementation of the six-agent kirana invoice auditing pipeline. Tasks follow the dependency chain: data models → catalog + storage → agents (1–6) → pipeline orchestrator → app entry point → frontend → tests. Fine-tuning scripts are pre-build tasks that must be completed before any inference code that loads the fine-tuned models.

The implementation language is **Python** (all agents, pipeline, storage, catalog, tracer) with **vanilla HTML/CSS/JS** for the frontend.

---

## Tasks

- [ ] 0. Pre-build: Fine-tune and publish models on HuggingFace Hub
  - [ ] 0.1 Fine-tune YOLO26n on Indian grocery dataset (Day 1)
    - Write `finetune/train_yolo26n.py` using Modal + Roboflow Indian Grocery Object Detection dataset
    - Export trained weights to ONNX format (`yolo26n_fmcg.onnx`) and `class_names.json`
    - Publish to `build-small-hackathon/yolo26n-indian-fmcg-detection` on HF Hub with model card
    - _Requirements: 8.4, 13.4, 14.2_
  - [ ] 0.2 Generate synthetic invoices and fine-tune MiniCPM-V 4.6 (Day 2)
    - Write `finetune/generate_invoices.py` — 500 synthetic Indian invoice images across 10 suppliers, 4 formats (printed GST, handwritten, Tally PDF, WhatsApp screenshot)
    - Write `finetune/train_minicpm_v.py` using QLoRA on Unsloth + Modal
    - Publish GGUF-quantised model (`model.gguf`, `mmproj.gguf`) to `build-small-hackathon/minicpm-v-4-6-indian-invoice-extraction`
    - _Requirements: 2.1, 2.3, 13.1, 14.1_
  - [ ] 0.3 Fine-tune MiniCPM5-1B for FMCG normalisation (Day 3)
    - Write `finetune/train_minicpm5_1b.py` — 2,000 synthetic `(raw_name, normalized_name)` pairs covering 200 FMCG SKUs, QLoRA on Unsloth + Modal
    - Publish GGUF-quantised model (`model.gguf`) to `build-small-hackathon/minicpm5-1b-indian-fmcg-normalizer`
    - _Requirements: 3.2, 13.2, 13.3, 14.3_

- [x] 1. Project scaffolding — directory structure, pinned dependencies, README skeleton
  - Create all directories: `agents/`, `static/`, `data/`, `tests/`, `finetune/`
  - Create `agents/__init__.py` (empty)
  - Write `requirements.txt` with exact pinned versions:
    - `gradio==6.16.0`, `llama-cpp-python==0.3.9`, `onnxruntime==1.21.0`
    - `Pillow==11.2.1`, `PyMuPDF==1.25.5`, `numpy==2.2.5`, `opencv-python-headless==4.11.0.86`
    - `huggingface_hub==0.30.2`, `datasets==3.6.0`, `pydantic==2.11.4`
    - `hypothesis==6.131.15`, `pytest==8.3.5`, `pytest-asyncio==0.25.3`
    - `python-multipart==0.0.20`, `httpx==0.28.1`
  - Write `README.md` skeleton with HF Space config header (`sdk: gradio`, `sdk_version: 6.16.0`), project description, and model download note
  - _Requirements: NFR-3.1, NFR-3.2, NFR-3.3_

- [x] 2. Data models — `models.py`
  - [x] 2.1 Implement all dataclasses in `models.py`
    - `InvoiceLineItem`: `product_raw`, `product_normalized`, `product_id`, `quantity`, `unit_price`, `gst_rate`, `line_total`
    - `InvoiceJSON`: `invoice_number`, `supplier`, `date`, `items`, `grand_total`, `extraction_warnings`; alias `NormalisedInvoice = InvoiceJSON`
    - `AnomalyFlag`: `flag_type` (Literal of 5 types), `product_id`, `product_name`, `amount_inr`, `description`, `action_item`, `metadata`
    - `LeakageReport`: all fields including `audit_run_id`, `anomaly_flags`, `total_leakage_inr`, `has_delivery_data`, etc.
    - `AgentTraceEntry`: all 8 fields; `CANONICAL_AGENT_ORDER` list constant
    - `CatalogEntry`: `product_id`, `canonical_name`, `hsn_code`, `gst_rate`, `category`, `brand`, `common_aliases`
    - `DeliveryCountMap = Dict[str, int]` type alias
    - `AuditProgressUpdate`: `stage` (Literal of 8 stages), `message`, `agent_name`, `duration_ms`
    - `PricingAgentMeta`: `skipped_price_checks`, `skipped_gst_checks`
    - _Requirements: 2.1, 6.1, 9.2, 10.1, 11.1_

- [x] 3. FMCG catalog data and loader — `data/fmcg_catalog.json` + `catalog.py`
  - [x] 3.1 Create `data/fmcg_catalog.json` with 200 FMCG SKUs
    - Cover 7 categories: biscuits (Parle-G 80g, Good Day 100g, Marie Light 100g, Bourbon 100g, Monaco 75g, Krackjack 100g), noodles (Maggi Masala 70g/140g, Yippee Magic Masala 70g), atta/flour (Aashirvaad Atta 5kg/10kg, Annapurna Atta 1kg/5kg), dairy (Amul Butter 100g/500g, Mother Dairy Dahi 400g, Amul Cheese Slices 200g), home care (Surf Excel 1kg/500g, Rin Bar 250g, Vim Dishwash Bar 200g/250g, Harpic 500ml/1L, Dettol Handwash 200ml), personal care (Colgate Strong Teeth 100g/200g, Pepsodent 150g, Lux Soap 100g, Lifebuoy Soap 100g, Dettol Soap 75g/125g, Parachute Coconut Oil 200ml/500ml, Head & Shoulders 200ml), beverages (Coke 200ml/500ml, Pepsi 250ml/600ml, Sprite 250ml/500ml, Thums Up 300ml, Frooti 200ml, Maaza 250ml)
    - Each entry: `product_id` (snake_case), `canonical_name`, `hsn_code`, `gst_rate`, `category`, `brand`, `common_aliases` (4–8 aliases per SKU)
    - _Requirements: 3.2, 4.1_
  - [x] 3.2 Implement `FMCGCatalog` class in `catalog.py`
    - `load()`: read `data/fmcg_catalog.json`, build three dicts: `_by_id`, `_by_alias` (alias → product_id, lowercased+stripped), `_all_ids`
    - `get_by_id(product_id)` → `Optional[CatalogEntry]`
    - `all_product_ids()` → `Set[str]`
    - `get_gst_rate(hsn_code)` → `Optional[float]`: prefix-match against `GST_LOOKUP` dict (20 HSN prefixes as in design)
    - `get_catalog()` module-level singleton function
    - _Requirements: 3.1, 4.1, 4.2_
  - [x]* 3.3 Write unit tests for catalog in `tests/test_catalog.py` _(skipped — tests not required)_

- [x] 4. Storage layer — `storage.py`
  - [x] 4.1 Implement `StorageManager` class in `storage.py`
    - `__init__(db_path)`: open SQLite connection; set `self.available = True/False`
    - `initialise_schema()`: create tables `invoices`, `price_history`, `agent_traces` with all indexes; run 90-day retention DELETE on `price_history` at startup
    - `save_invoice(audit_run_id, invoice: InvoiceJSON)`: INSERT into `invoices`; serialize `InvoiceJSON` to JSON string
    - `save_price_history(audit_run_id, invoice: NormalisedInvoice)`: INSERT one row per line item with non-null `product_id`
    - `get_price_history(product_id)` → `List[float]`: SELECT `unit_price` WHERE `product_id = ?` AND `audit_date >= date('now', '-90 days')`
    - `invoice_number_exists(invoice_number)` → `Optional[str]`: return prior `audit_run_id` if found
    - `save_audit_run(audit_run_id, trace_json)`: INSERT into `agent_traces` with `published=0`
    - `mark_trace_published(audit_run_id)`: UPDATE `agent_traces SET published=1`
    - `get_recent_audits(limit)` → `List[Dict]`: JOIN `invoices` + `agent_traces`, return summary dicts
    - Handle `sqlite3.OperationalError` on all methods: set `self.available = False`, log warning
    - _Requirements: 16.1, 16.2, 16.3, 16.4, 16.5_
  - [x]* 4.2 Write unit tests for storage in `tests/test_storage.py` _(skipped — tests not required)_

- [x] 5. Agent Tracer — `tracer.py`
  - [x] 5.1 Implement `AgentTracer` class in `tracer.py`
    - `__init__(hf_token)`: store token; init empty entry buffer list
    - `collect(entry: AgentTraceEntry)`: append to buffer
    - `finalise(audit_run_id)` → `List[AgentTraceEntry]`: return buffer and clear it
    - `publish_async(audit_run_id, entries, storage)`: start daemon `threading.Thread` targeting `_publish_with_retry`
    - `_publish_with_retry(audit_run_id, entries, storage)`: call `storage.save_audit_run()`; loop `MAX_RETRIES=3` times, calling `_publish_to_hf_hub()`; on failure sleep `BACKOFF_BASE_SECONDS ** (attempt+1)` (2s, 4s, 8s); log final failure without raising
    - `_publish_to_hf_hub(audit_run_id, entries)`: use `HfApi.upload_file()` to append `traces/{audit_run_id}.json` to `build-small-hackathon/kirana-detective-traces` dataset repo; row: `{audit_run_id, trace_json, timestamp}`; must NOT include raw invoice bytes, photos, or PII
    - Implement `_make_trace_entry()` module-level helper: captures `timestamp_start` (ISO 8601 UTC), `timestamp_end`, `duration_ms` from `time.monotonic()`
    - _Requirements: 11.1, 11.2, 11.3, 11.4, 11.5, 11.6_

- [x] 6. Agent 1: Invoice Extractor — `agents/invoice_extractor.py`
  - [x] 6.1 Implement `InvoiceExtractorAgent` class
    - `__init__(llm: Llama)`: store vision LLM handle; set `MODEL_REPO`, `AGENT_NAME = "Invoice_Extractor"`, `AGENT_VERSION = "1.0.0"`
    - `extract(file_path, audit_run_id)` → `Tuple[InvoiceJSON, AgentTraceEntry]`:
      - Validate file format (JPEG/PNG/WEBP/PDF) and size (≤20 MB); raise `ValidationError("UNSUPPORTED_FORMAT")` / `ValidationError("FILE_TOO_LARGE")` on failure
      - For PDFs: use `PyMuPDF` (`fitz`) to render all pages to images, merge extracted items into single `InvoiceJSON`
      - Build chat message with `MiniCPMv26ChatHandler` image input; request JSON output with schema: `{invoice_number, supplier, date, items, grand_total, extraction_warnings}`
      - Parse LLM JSON response; on malformed JSON retry once with explicit JSON schema in prompt; on second failure return empty `InvoiceJSON` with all fields null + warning
      - Apply 30-second timeout via threading; on timeout return partial result with `extraction_warnings`
      - Return `(InvoiceJSON, AgentTraceEntry)` — trace input_summary: `"{size}KB {format}"`, output_summary: `"{n} line items extracted; {w} warnings"`
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.6, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 13.1, 15.2_
  - [x]* 6.2 Write unit tests for invoice extractor _(skipped — tests not required)_

- [x] 7. Agent 2: Product Matcher — `agents/product_matcher.py`
  - [x] 7.1 Implement `ProductMatcherAgent` class
    - `__init__(llm: Llama, catalog: FMCGCatalog)`: store both; `MODEL_REPO`, `AGENT_NAME = "Product_Matcher"`, `AGENT_VERSION = "1.0.0"`
    - `normalize_single(product_raw)` → `Tuple[Optional[str], Optional[str]]`:
      - First try direct alias lookup in `catalog._by_alias` (O(1), case-insensitive + whitespace-normalised)
      - If alias miss: call LLM with prompt listing catalog canonical names, requesting best-match `product_id`
      - Validate returned `product_id` against `catalog.all_product_ids()`; if not found set `product_id = None`
      - Return `(product_normalized, product_id)`
    - `normalize(invoice: InvoiceJSON, audit_run_id)` → `Tuple[NormalisedInvoice, AgentTraceEntry]`:
      - Iterate `invoice.items`; call `normalize_single()` for each; populate `product_normalized` and `product_id` in-place
      - Collect unmatched items (product_id is None) into `unmatched_products` list on invoice
      - Apply 20-second total timeout; mark remaining items as unmatched on timeout
      - Trace output_summary: `"{n} items; {m} unmatched"`
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 13.2, 15.3_
  - [x]* 7.2 Write unit tests for product matcher _(skipped — tests not required)_

- [x] 8. Agent 3: Pricing Agent — `agents/pricing_agent.py`
  - [x] 8.1 Implement `PricingAgent` class
    - `__init__(storage, catalog, price_anomaly_threshold=1.05)`: store all; `AGENT_NAME = "Pricing_Agent"`, `AGENT_VERSION = "1.0.0"`
    - `_check_price_anomaly(item, historical_prices)` → `Optional[AnomalyFlag]`
    - `_check_gst_mismatch(item)` → `Optional[AnomalyFlag]`
    - `_check_duplicate_charges(items)` → `List[AnomalyFlag]`
    - `_check_duplicate_invoice(invoice_number)` → `Optional[AnomalyFlag]`
    - `run(invoice, audit_run_id)` → `Tuple[List[AnomalyFlag], PricingAgentMeta, AgentTraceEntry]`
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 6.1, 6.2, 6.3, 6.4, 16.5, 15.5_
  - [x]* 8.2 Write unit tests for pricing agent _(skipped — tests not required)_

- [x] 9. Agent 4: Visual Counter — `agents/visual_counter.py`
  - [x] 9.1 Implement `VisualCounterAgent` class
    - `__init__(session: onnxruntime.InferenceSession, class_names: List[str])`: store both; `INPUT_SIZE=640`, `CONF_THRESHOLD=0.25`, `IOU_THRESHOLD=0.45`
    - `_preprocess(image_path)` → `np.ndarray`: open with Pillow, resize 640×640, normalize, CHW, batch
    - `_postprocess(raw_output, orig_shape)` → `Dict[str, int]`: NMS + confidence filter → class counts
    - `count_photos(photo_paths, audit_run_id)` → `Tuple[DeliveryCountMap, List[str], AgentTraceEntry]`
    - Handles None session gracefully (skips with warning trace)
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 13.4, 15.4_
  - [x]* 9.2 Write unit tests for visual counter _(skipped — tests not required)_

- [x] 10. Agent 5: Reconciliation Agent — `agents/reconciliation_agent.py`
  - [x] 10.1 Implement `ReconciliationAgent` class
    - `AGENT_NAME = "Reconciliation_Agent"`, `AGENT_VERSION = "1.0.0"`
    - `run(invoice, delivery_count_map, audit_run_id)` → `Tuple[List[AnomalyFlag], List[str], AgentTraceEntry]`
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 15.5_
  - [x]* 10.2 Write unit tests for reconciliation _(skipped — tests not required)_

- [x] 11. Agent 6: Savings Agent — `agents/savings_agent.py`
  - [x] 11.1 Implement `SavingsAgent` class
    - `__init__(llm: Llama)`: store LLM; `MODEL_REPO`, `AGENT_NAME = "Savings_Agent"`, `AGENT_VERSION = "1.0.0"`
    - `_compute_total_leakage(flags)` → `float`
    - `_build_template_report(...)` → `LeakageReport`: pure Python, no LLM
    - `generate_report(...)` → `Tuple[LeakageReport, AgentTraceEntry]`: LLM with 15s threading timeout → template fallback
    - _Requirements: 10.1, 10.2, 10.4, 10.6, 10.7, 13.3, 15.6_
  - [x]* 11.2 Write unit tests for savings agent _(skipped — tests not required)_

- [x] 12. Checkpoint — Run all unit tests and verify core agent logic _(tests skipped per user decision)_

- [x] 13. Pipeline orchestrator — `pipeline.py`
  - [x] 13.1 Implement `AuditOrchestrator` class in `pipeline.py`
    - `__init__(...)`: store all agent references
    - `run_audit(invoice_file_path, delivery_photo_paths, supplier_name)` → `Generator[AuditProgressUpdate, None, LeakageReport]`
    - Sequence: Agent 1 → 2 → 3 → 4 (if photos) → 5 (if photos) → 6; stub trace entries when agents skipped
    - `storage.save_invoice()`, `tracer.finalise()`, `tracer.publish_async()` after Agent 6
    - _Requirements: 11.1, 11.2, 11.6, 16.1, 16.2_
  - [x]* 13.2 Write integration tests for pipeline _(skipped — tests not required)_

- [x] 14. Backend entry point — `app.py`
  - [x] 14.1 Implement startup model loading in `app.py`
    - `load_models()`: downloads all 5 model files via `hf_hub_download()`; inits vision LLM, text LLM, ONNX session
    - Graceful degraded mode if models unavailable
    - _Requirements: 13.1, 13.2, 13.3, 13.4, 13.5, NFR-3.3_
  - [x] 14.2 Implement `gr.Server` application and API endpoints in `app.py`
    - `app = gr.Server()` with `gr.set_static_paths(["static/"])`
    - `@app.get("/")` → `static/index.html` as `HTMLResponse`
    - `@app.post("/api/audit")` → SSE streaming via `StreamingResponse` + thread + queue
    - `@app.get("/api/history")` → `storage.get_recent_audits()`
    - `@app.get("/api/health")` → models/storage status
    - `@app.api(name="health_check")` → Gradio-client-compatible endpoint
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 7.1, 7.2, 7.3, 12.1, 12.2, 12.3, 13.6, NFR-2.1, NFR-2.2_

- [x] 15. Custom frontend — `static/index.html`
  - [x] 15.1 Implement Screen 1: Upload page
    - Single-file with all CSS inline; design tokens `--color-primary: #1a1a2e`, `--color-accent: #e94560`, `--color-success: #0f9b58`, `--font-size-rupee: 32px`, `--container-max-width: 480px`
    - Invoice dropzone (JPEG/PNG/WEBP/PDF, 20 MB), delivery photo grid (up to 5, with thumbnails), supplier input
    - Client-side `validateInvoiceFile()`, `runBtn` disabled during audit
    - Mobile-first, no horizontal scroll at 360px
    - _Requirements: 1.1, 1.5, 7.1, 7.2, 7.3, 7.4, 7.6, 12.1, 12.4, 12.5, NFR-1.3_
  - [x] 15.2 Implement progress overlay and Screen 2: Results dashboard
    - Progress screen: 6-agent status list with ○/⟳/✓ icons + duration; fetch-based SSE stream
    - Results dashboard: leakage hero card, per-flag cards colour-coded, action items list, invoice metadata
    - `formatRupees()` with `toLocaleString("en-IN")`; total leakage ≥32px; "INVOICE PASSED ALL CHECKS" zero state
    - "NEW AUDIT" reset button
    - _Requirements: 10.3, 10.5, 10.6, 10.7, 12.4, 12.6, 12.7, 12.8_

- [x] 16. Property-based tests — `tests/test_properties.py` _(skipped — tests not required)_

- [x] 17. Checkpoint — Run all tests _(skipped — tests not required)_

- [ ] 18. HF Space deployment — `README.md` and model verification
  - [ ] 18.1 Finalise `README.md` with HF Space config and model download verification
    - Add YAML front-matter: `sdk: gradio`, `sdk_version: 6.16.0`, `app_file: app.py`, `title: Kirana Detective AI`, `short_description: AI invoice auditor for kirana stores`, `license: mit`, `tags: [invoice-audit, llm, yolo, gguf, gradio]`
    - Document all three model repos (`build-small-hackathon/minicpm-v-4-6-indian-invoice-extraction`, `build-small-hackathon/minicpm5-1b-indian-fmcg-normalizer`, `build-small-hackathon/yolo26n-indian-fmcg-detection`)
    - Add section: "Model download verification" — describe `hf_hub_download()` usage and expected cache paths
    - Add "Running locally" section with `pip install -r requirements.txt` + `python app.py`
    - Add "Hackathon badges" section listing Off the Grid, Llama Champion, Off-Brand, Sharing is Caring, Well-Tuned, Tiny Titan
    - _Requirements: NFR-3.1, NFR-3.2, NFR-3.3, NFR-4.2_
  - [ ] 18.2 Add model download verification script
    - Write `verify_models.py`: call `hf_hub_download()` for all 5 model files; print file sizes and paths; exit non-zero if any file missing
    - _Requirements: 13.5, NFR-3.3_

---

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP — the pipeline will still function, just with less test coverage.
- Pre-build tasks (Task 0) must be completed before any agent inference code is run with real model weights. During development, mock the models.
- All monetary values displayed must use the ₹ symbol with two decimal places.
- The two LLMs (`vision_llm` and `text_llm`) are loaded once at startup and kept in memory for the full Audit_Run — do not hot-swap or lazy-load them.
- SQLite degraded mode (Task 4) must be implemented before the pipeline (Task 13) is wired, since `PricingAgent` checks `storage.available`.
- Property tests in Task 16 require all agent logic (Tasks 6–11) to be implemented first; the tests mock the LLM backends but call real agent orchestration code.
