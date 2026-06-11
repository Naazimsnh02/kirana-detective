# Requirements Document — Kirana Detective AI

## Introduction

Kirana Detective AI is an AI-powered invoice and delivery auditor for Indian kirana (small grocery) stores. It is a hackathon project for the Hugging Face Build Small Hackathon 2026 (Track 1: Backyard AI, deadline June 15 2026).

The system helps store owners detect profit leakage by running a six-agent pipeline:
1. Extracting structured data from invoice images using a fine-tuned vision model (MiniCPM-V 4.6 GGUF via llama.cpp)
2. Normalising raw distributor product names to a canonical Indian FMCG catalog (MiniCPM5-1B GGUF via llama.cpp)
3. Detecting price anomalies against stored historical invoices (rule-based arithmetic)
4. Detecting duplicate invoice line items (rule-based string matching)
5. Counting products in delivery photos (YOLO26n ONNX, fine-tuned on Indian grocery data)
6. Reconciling invoice quantities against detected delivery quantities and producing a ₹-denominated profit leakage report

The primary user is **Ravi** — a Chennai kirana store owner who receives 3–5 distributor invoices per week over WhatsApp and loses approximately ₹3,000–₹8,000 per month to undetected billing errors. The interface must be operable on an Android phone by a user with low technical skill (tap-and-see).

All inference runs locally with no cloud API calls (Off the Grid badge). Both language models are served via llama.cpp GGUF (Llama Champion badge). The app uses a custom Gradio 6.x frontend via `gr.Server` (Off-Brand badge). Agent traces are published to a HuggingFace Hub dataset (Sharing is Caring badge). Three fine-tuned models are published on HF Hub (Well-Tuned badge).

---

## Glossary

- **System**: The Kirana Detective AI application as a whole.
- **Invoice_Extractor**: Agent 1 — the MiniCPM-V 4.6 GGUF vision model that performs OCR and structured extraction of invoice images.
- **Product_Matcher**: Agent 2 — the MiniCPM5-1B GGUF model that normalises raw product names from an invoice to canonical FMCG catalog entries.
- **Pricing_Agent**: Agent 3 — the rule-based Python module that detects price anomalies by comparing current invoice prices against stored historical invoice data.
- **Visual_Counter**: Agent 4 — the YOLO26n ONNX model that detects and counts FMCG products in delivery photos.
- **Reconciliation_Agent**: Agent 5 — the rule-based Python module that compares invoice quantities against detected delivery quantities and flags shortages.
- **Savings_Agent**: Agent 6 — the MiniCPM5-1B GGUF model that aggregates all flags and produces a ₹-denominated profit leakage report with action items.
- **Invoice_JSON**: The structured JSON object produced by the Invoice_Extractor, containing invoice metadata and a list of line items.
- **Normalised_Invoice**: An Invoice_JSON where every `product_raw` field has been replaced with a canonical `product_normalized` value and a `product_id` from the FMCG catalog.
- **FMCG_Catalog**: The canonical list of Indian FMCG product names and identifiers used as the normalisation target.
- **Historical_Invoices**: Previously audited and stored Invoice_JSON records, keyed by `product_id`, used as the price comparison baseline.
- **Anomaly_Flag**: A structured record indicating a detected issue (pricing anomaly, shortage, or duplicate) with an associated ₹ amount.
- **Leakage_Report**: The final structured output of the Savings_Agent containing all Anomaly_Flags and a total ₹ leakage figure.
- **Agent_Trace**: A time-ordered log of one entry per agent call within a single audit run, published to HuggingFace Hub.
- **Audit_Run**: A single end-to-end pipeline execution triggered by a user uploading an invoice and optional delivery photos.
- **Delivery_Count_Map**: A dictionary mapping `product_id` to the integer count of units detected across all delivery photos for a single Audit_Run.
- **HF_Space**: The Hugging Face Space hosting the production Gradio application.
- **gr.Server**: The Gradio 6.x class that serves a fully custom HTML/CSS/JS frontend with API endpoints.
- **GST**: Goods and Services Tax — Indian indirect tax applied at rates of 0%, 5%, 12%, 18%, or 28% depending on product category.
- **HSN_Code**: Harmonised System of Nomenclature code used in Indian GST invoices to classify products and determine the applicable GST rate.
- **Price_Anomaly_Threshold**: The configurable multiplier above which a current unit price is considered anomalous relative to the maximum historical price for the same product. Default value: 1.05 (5% above historical maximum).
- **Duplicate_Key**: The tuple `(product_id, quantity, unit_price)` used to identify duplicate line items within a single invoice.

---

## Requirements

### Requirement 1: Invoice Image and PDF Upload

**User Story:** As Ravi, I want to upload an invoice photo, PDF, or WhatsApp screenshot from my Android phone, so that the System can automatically read all the invoice details without me typing anything.

#### Acceptance Criteria

1. THE System SHALL accept invoice uploads in JPEG, PNG, WEBP, and PDF formats.
2. THE System SHALL accept invoice files up to 20 MB in size.
3. WHEN a user submits a file with an unsupported format, THE System SHALL display an error message identifying the unsupported format and listing the accepted formats.
4. WHEN a user submits a file exceeding 20 MB, THE System SHALL display an error message stating the file size limit.
5. THE System SHALL display an upload progress indicator while a file is being transmitted.
6. WHEN a PDF containing multiple pages is uploaded, THE System SHALL extract invoice data from all pages and merge the results into a single Invoice_JSON.

---

### Requirement 2: Invoice OCR and Structured Extraction

**User Story:** As Ravi, I want the System to read all the details from my invoice image automatically, so that I don't have to manually enter product names, quantities, or prices.

#### Acceptance Criteria

1. WHEN a supported invoice file is uploaded, THE Invoice_Extractor SHALL produce a valid Invoice_JSON containing the fields: `invoice_number`, `supplier`, `date`, `items`, and `grand_total`.
2. WHEN an invoice contains mixed English and Tamil, Hindi, or Telugu text, THE Invoice_Extractor SHALL extract product names, quantities, and prices regardless of the script used.
3. THE Invoice_Extractor SHALL extract invoice data from the following four Indian invoice formats: printed GST bill, handwritten bill, Tally export PDF, and WhatsApp screenshot.
4. WHEN the Invoice_Extractor cannot extract a required field from the invoice image, THE Invoice_Extractor SHALL set that field to `null` in the Invoice_JSON and include the field name in an `extraction_warnings` list.
5. WHEN an invoice line item contains a GST rate, THE Invoice_Extractor SHALL include the `gst_rate` as a numeric percentage value in that line item.
6. THE Invoice_Extractor SHALL complete extraction of a single invoice within 30 seconds on the target hardware (CPU, HF Space free tier).
7. WHEN extraction completes, THE System SHALL display the extracted Invoice_JSON to the user for review before proceeding.

---

### Requirement 3: Product Name Normalisation

**User Story:** As Ravi, I want the System to recognise product names even when my distributor writes them in abbreviated or inconsistent ways, so that the System can compare prices across different invoices from different suppliers.

#### Acceptance Criteria

1. WHEN an Invoice_JSON contains a line item with a `product_raw` value, THE Product_Matcher SHALL produce a `product_normalized` canonical name and a `product_id` from the FMCG_Catalog for that line item.
2. THE Product_Matcher SHALL normalise product name variants for the top 200 Indian FMCG SKUs covering the categories: biscuits, noodles, atta/flour, dairy, home care, personal care, and beverages.
3. WHEN the Product_Matcher cannot match a `product_raw` value to any FMCG_Catalog entry with sufficient confidence, THE Product_Matcher SHALL set `product_id` to `null` and `product_normalized` to the original `product_raw` value, and include the item in an `unmatched_products` list in the Normalised_Invoice.
4. THE Product_Matcher SHALL map all of the following example raw name variants to the same canonical product: `MAGGI 70GM`, `MAGGI NDL`, `MAGGI MASALA`, and `MAGGI 70G` — all normalising to `Nestle Maggi Masala Noodles 70g`.
5. THE Product_Matcher SHALL map all of the following example raw name variants to the same canonical product: `SURF XL 1K`, `SURF EXCEL 1KG`, and `SURF XL 1KG` — all normalising to `Surf Excel Washing Powder 1kg`.
6. THE Product_Matcher SHALL complete normalisation of a full invoice (up to 50 line items) within 20 seconds on the target hardware.
7. FOR ALL valid Invoice_JSON inputs, THE Product_Matcher SHALL produce a Normalised_Invoice where every line item's `product_id` is either a valid FMCG_Catalog identifier or `null` — no fabricated identifiers shall appear (no hallucination property).

---

### Requirement 4: GST Rate Validation

**User Story:** As Ravi, I want the System to check whether my distributor has applied the correct GST rate to each product, so that I can catch overcharging on tax.

#### Acceptance Criteria

1. THE System SHALL maintain a GST rate lookup table mapping HSN_Code ranges to rates of 0%, 5%, 12%, 18%, or 28% covering at minimum: fresh produce (0%), packaged food and atta (5%), butter and ghee (12%), soap, shampoo, toothpaste, and detergent (18%), and aerated drinks (28%).
2. WHEN a Normalised_Invoice line item has a known `product_id` with an associated HSN_Code and the invoice `gst_rate` differs from the lookup table rate, THE Pricing_Agent SHALL produce an Anomaly_Flag of type `gst_mismatch` with the expected rate, the charged rate, and the ₹ overcharge amount for that line.
3. WHEN a Normalised_Invoice line item has a `product_id` of `null`, THE Pricing_Agent SHALL skip GST validation for that line item and record it in the Leakage_Report's `skipped_gst_checks` list.
4. THE Pricing_Agent SHALL calculate the ₹ overcharge amount for a GST mismatch as: `quantity × unit_price × (charged_gst_rate − expected_gst_rate) / 100`.

---

### Requirement 5: Price Anomaly Detection

**User Story:** As Ravi, I want the System to alert me when a distributor charges a significantly higher price than usual for a product, so that I can question the increase before paying.

#### Acceptance Criteria

1. WHEN a Normalised_Invoice line item has a `product_id` matching at least one entry in Historical_Invoices, THE Pricing_Agent SHALL compare the current `unit_price` against the maximum `unit_price` for the same `product_id` across all stored Historical_Invoices.
2. WHEN `current_unit_price > max(historical_unit_prices) × Price_Anomaly_Threshold`, THE Pricing_Agent SHALL produce an Anomaly_Flag of type `price_anomaly` containing: `product_id`, `current_unit_price`, `max_historical_price`, the percentage increase, and the ₹ excess charge calculated as `quantity × (current_unit_price − max_historical_price)`.
3. WHEN `current_unit_price ≤ max(historical_unit_prices) × Price_Anomaly_Threshold`, THE Pricing_Agent SHALL NOT produce a `price_anomaly` Anomaly_Flag for that line item.
4. WHEN a Normalised_Invoice line item has a `product_id` of `null` or no matching entry in Historical_Invoices, THE Pricing_Agent SHALL skip price anomaly detection for that line item and add the item to the Leakage_Report's `skipped_price_checks` list.
5. THE Price_Anomaly_Threshold SHALL be configurable by the operator and SHALL default to 1.05.
6. THE Pricing_Agent SHALL store each audited invoice's line item prices in Historical_Invoices after a completed Audit_Run, so that future audits have an updated price history.

---

### Requirement 6: Duplicate Charge Detection

**User Story:** As Ravi, I want the System to detect if my distributor has charged me twice for the same product on one invoice, so that I don't pay for the same goods twice.

#### Acceptance Criteria

1. WHEN a Normalised_Invoice contains two or more line items sharing the same Duplicate_Key `(product_id, quantity, unit_price)` and `product_id` is not `null`, THE Pricing_Agent SHALL produce an Anomaly_Flag of type `duplicate_charge` containing: `product_id`, the number of duplicate occurrences, and a ₹ duplicate amount calculated as `(occurrences − 1) × quantity × unit_price`.
2. WHEN no line items in a Normalised_Invoice share the same Duplicate_Key, THE Pricing_Agent SHALL NOT produce a `duplicate_charge` Anomaly_Flag.
3. WHEN the same `invoice_number` has already been processed in a prior Audit_Run and stored in Historical_Invoices, THE Pricing_Agent SHALL produce an Anomaly_Flag of type `duplicate_invoice` referencing the original Audit_Run identifier.
4. THE Pricing_Agent SHALL treat `product_id` comparison as case-insensitive and whitespace-normalised when evaluating Duplicate_Keys.

---

### Requirement 7: Delivery Photo Upload

**User Story:** As Ravi, I want to upload photos of the goods delivered to my shop, so that the System can count what was actually received and compare it to the invoice.

#### Acceptance Criteria

1. THE System SHALL accept between 1 and 5 delivery photo files per Audit_Run.
2. THE System SHALL accept delivery photos in JPEG, PNG, and WEBP formats.
3. THE System SHALL accept individual delivery photo files up to 10 MB each.
4. WHEN a user submits more than 5 delivery photos, THE System SHALL display an error message stating the 5-photo limit and allow the user to remove photos before resubmitting.
5. WHEN no delivery photos are uploaded, THE System SHALL complete the invoice audit (Requirements 2–6) and produce a Leakage_Report that omits delivery reconciliation results, with a note indicating no delivery photos were provided.
6. THE System SHALL display a thumbnail preview of each uploaded delivery photo before the audit begins.

---

### Requirement 8: Product Counting from Delivery Photos

**User Story:** As Ravi, I want the System to automatically count the products visible in my delivery photos, so that I know exactly how many items arrived.

#### Acceptance Criteria

1. WHEN one or more delivery photos are uploaded, THE Visual_Counter SHALL process each photo and produce a per-photo count dictionary mapping each detected `product_id` to an integer count of detected instances.
2. THE Visual_Counter SHALL aggregate per-photo count dictionaries into a single Delivery_Count_Map by summing counts for each `product_id` across all photos.
3. THE Visual_Counter SHALL detect and count at minimum the following product categories in delivery photos: biscuit packets, noodle packets, detergent packs, cooking oil bottles, carbonated beverage bottles and cans, and dairy cartons.
4. THE Visual_Counter SHALL operate on the ONNX-exported YOLO26n model using onnxruntime on CPU with no cloud inference calls.
5. WHEN the Visual_Counter detects no products in a delivery photo, THE Visual_Counter SHALL record zero counts for that photo and include the photo filename in a `low_confidence_photos` list in the Leakage_Report.
6. THE Visual_Counter SHALL complete counting for up to 5 delivery photos within 60 seconds on the target hardware (CPU).
7. THE Visual_Counter SHALL achieve at minimum 80% accuracy on delivery carton photos of the top 10 Indian FMCG products present in the fine-tuning dataset, measured as the proportion of correctly counted items within ±1 unit tolerance.

---

### Requirement 9: Invoice vs. Delivery Reconciliation

**User Story:** As Ravi, I want the System to compare what was on my invoice against what was actually delivered, so that I can immediately identify missing products and their monetary value.

#### Acceptance Criteria

1. WHEN both a Normalised_Invoice and a Delivery_Count_Map are available, THE Reconciliation_Agent SHALL compare the `quantity` for each line item in the Normalised_Invoice against the corresponding count in the Delivery_Count_Map using `product_id` as the join key.
2. WHEN `invoice_quantity > delivered_quantity` for a line item with a non-null `product_id`, THE Reconciliation_Agent SHALL produce an Anomaly_Flag of type `delivery_shortage` containing: `product_id`, `invoice_quantity`, `delivered_quantity`, `shortage_quantity` equal to `invoice_quantity − delivered_quantity`, and `shortage_value` equal to `shortage_quantity × unit_price`.
3. WHEN `invoice_quantity ≤ delivered_quantity` for a line item, THE Reconciliation_Agent SHALL NOT produce a `delivery_shortage` Anomaly_Flag for that item.
4. WHEN a Normalised_Invoice line item has a non-null `product_id` that does not appear in the Delivery_Count_Map, THE Reconciliation_Agent SHALL treat the delivered quantity as 0 and produce a `delivery_shortage` Anomaly_Flag accordingly.
5. WHEN a `product_id` appears in the Delivery_Count_Map but not in the Normalised_Invoice, THE Reconciliation_Agent SHALL record it in a `unexpected_deliveries` list in the Leakage_Report without raising an Anomaly_Flag.
6. THE Reconciliation_Agent SHALL NOT produce a `delivery_shortage` Anomaly_Flag for any line item whose `product_id` is `null`.

---

### Requirement 10: Profit Leakage Report Generation

**User Story:** As Ravi, I want to see a clear summary of everything suspicious found in my invoice, expressed in rupees, so that I know exactly how much I am losing and what to do about it.

#### Acceptance Criteria

1. WHEN all upstream agents have completed processing, THE Savings_Agent SHALL produce a Leakage_Report containing: a list of all Anomaly_Flags, a `total_leakage_inr` figure, and a list of action items in plain English.
2. THE Savings_Agent SHALL calculate `total_leakage_inr` as the arithmetic sum of the ₹ amounts from all Anomaly_Flags in the Leakage_Report.
3. THE System SHALL display the Leakage_Report as a dashboard with separate ₹-denominated cards for pricing issues, delivery shortages, and duplicate charges, and a prominent total leakage figure.
4. THE Savings_Agent SHALL generate at least one action item for each Anomaly_Flag, specifying who the user should contact and what to request (e.g., credit note, price clarification).
5. THE System SHALL display the Leakage_Report within 5 seconds of the Savings_Agent completing report generation.
6. WHEN `total_leakage_inr` is 0 and no Anomaly_Flags are present, THE System SHALL display a confirmation message indicating the invoice passed all checks.
7. THE System SHALL present all monetary values in Indian Rupees using the ₹ symbol with two decimal places.

---

### Requirement 11: Agent Trace Logging

**User Story:** As a hackathon judge, I want the System to record and publish every agent call with its inputs, outputs, and timing, so that the multi-agent architecture is transparent and verifiable.

#### Acceptance Criteria

1. THE System SHALL create one Agent_Trace entry for each agent call within an Audit_Run, capturing: `agent_name`, `agent_version`, `audit_run_id`, `timestamp_start`, `timestamp_end`, `duration_ms`, `input_summary`, and `output_summary`.
2. THE System SHALL record Agent_Trace entries in the sequential pipeline order: Invoice_Extractor → Product_Matcher → Pricing_Agent → Visual_Counter → Reconciliation_Agent → Savings_Agent.
3. THE System SHALL publish the complete Agent_Trace for each Audit_Run as a row in the HuggingFace Hub dataset `build-small-hackathon/kirana-detective-traces` within 10 seconds of the Audit_Run completing.
4. WHEN the HuggingFace Hub dataset is unreachable, THE System SHALL save the Agent_Trace locally and retry publication with exponential back-off up to 3 attempts.
5. THE Agent_Trace SHALL NOT include raw invoice image bytes, raw delivery photo bytes, or any personally identifiable information from the invoice.
6. THE System SHALL assign a unique `audit_run_id` (UUID v4) to each Audit_Run and include it in every Agent_Trace entry and the Leakage_Report.

---

### Requirement 12: Custom Gradio Frontend

**User Story:** As Ravi, I want to use a clean, simple mobile-friendly app that shows me exactly what to do at each step, so that I can complete an audit without any technical knowledge.

#### Acceptance Criteria

1. THE System SHALL serve the frontend using `gr.Server` from Gradio 6.16.0 with a custom HTML/CSS/JS interface, not the default Gradio theme.
2. THE System SHALL expose invoice upload, delivery photo upload, supplier name input, and audit submission as REST API endpoints accessible via `@app.api()`.
3. THE System SHALL serve the HTML/CSS/JS frontend shell via `@app.get("/")`.
4. THE System SHALL display a two-screen workflow: Screen 1 for uploads and Screen 2 for the results dashboard.
5. THE System SHALL be operable on an Android mobile browser without horizontal scrolling on a 360px wide viewport.
6. THE System SHALL display audit progress — with one status update per completed agent — while the pipeline is running.
7. THE System SHALL use colour-coded cards for the results dashboard: red for anomalies, green for passed checks.
8. WHERE the user's browser supports it, THE System SHALL display the ₹ total leakage figure in a font size of at least 32px on the results screen.

---

### Requirement 13: Local-Only Inference

**User Story:** As a hackathon entrant, I want every model inference call to run locally without calling any cloud AI APIs, so that the application qualifies for the Off the Grid badge and runs on a Hugging Face Space without external dependencies.

#### Acceptance Criteria

1. THE Invoice_Extractor SHALL run MiniCPM-V 4.6 inference exclusively via transformers (`AutoModel.chat()`) using the merged model `build-small-hackathon/minicpm-v-4-6-indian-invoice-extraction-merged`, with no HTTP calls to any external AI API.
2. THE Product_Matcher SHALL run MiniCPM5-1B inference exclusively via llama-cpp-python using the GGUF-quantised model file `build-small-hackathon/minicpm5-1b-indian-fmcg-normalizer`, with no HTTP calls to any external AI API.
3. THE Savings_Agent SHALL run MiniCPM5-1B inference exclusively via llama-cpp-python using the GGUF-quantised model file `build-small-hackathon/minicpm5-1b-indian-fmcg-normalizer`, with no HTTP calls to any external AI API.
4. THE Visual_Counter SHALL run YOLO26n inference exclusively via onnxruntime using the locally-stored ONNX model file `build-small-hackathon/yolo26n-indian-fmcg-detection`, with no HTTP calls to any external AI API.
5. THE System SHALL load all model files from the HuggingFace Hub cache at startup and SHALL NOT download model files during an Audit_Run.
6. WHILE operating in inference mode, THE System SHALL make no outbound HTTP calls except to the HuggingFace Hub dataset API for Agent_Trace publication (Requirement 11).

---

### Requirement 14: Published Fine-Tuned Models

**User Story:** As a hackathon entrant, I want to publish three domain-specific fine-tuned models on HuggingFace Hub, so that the application qualifies for the Well-Tuned badge.

#### Acceptance Criteria

1. THE System SHALL use the model `build-small-hackathon/minicpm-v-4-6-indian-invoice-extraction-merged` — a MiniCPM-V 4.6 model fine-tuned via QLoRA and merged (LoRA weights baked into base), trained on 500 synthetic Indian invoice images across 10 suppliers and 4 invoice formats.
2. THE System SHALL use the model `build-small-hackathon/yolo26n-indian-fmcg-detection` — a YOLO26n model fine-tuned on the Roboflow Indian Grocery Object Detection dataset, exported to ONNX format.
3. THE System SHALL use the model `build-small-hackathon/minicpm5-1b-indian-fmcg-normalizer` — a MiniCPM5-1B model fine-tuned via QLoRA on Unsloth and Modal using 2,000 synthetic (raw_name, normalized_name) pairs covering the top 200 Indian FMCG SKUs.
4. THE System SHALL reference each published model by its HuggingFace Hub repository identifier in the application configuration.

---

### Requirement 15: End-to-End Audit Performance

**User Story:** As Ravi, I want the complete audit to finish in under 60 seconds, so that I can review results before my next customer arrives.

#### Acceptance Criteria

1. THE System SHALL complete a full Audit_Run — from invoice upload submission to Leakage_Report display — within 60 seconds on the target hardware (HF Space free tier CPU) for a single-page invoice and up to 3 delivery photos.
2. THE Invoice_Extractor SHALL complete OCR extraction within 30 seconds (as stated in Requirement 2).
3. THE Product_Matcher SHALL complete normalisation within 20 seconds (as stated in Requirement 3).
4. THE Visual_Counter SHALL complete counting of up to 5 photos within 60 seconds (as stated in Requirement 8).
5. THE Reconciliation_Agent and Pricing_Agent SHALL each complete their rule-based processing within 2 seconds for invoices with up to 50 line items.
6. THE Savings_Agent SHALL complete report generation within 15 seconds.

---

### Requirement 16: Data Storage and Invoice History

**User Story:** As Ravi, I want the System to remember past invoice prices so that it can detect when a distributor raises prices on me.

#### Acceptance Criteria

1. THE System SHALL persist each completed Invoice_JSON to local SQLite storage indexed by `audit_run_id`, `invoice_number`, `supplier`, and `date`.
2. THE System SHALL persist price history per `product_id` in local SQLite, recording `unit_price`, `invoice_number`, `supplier`, and `audit_date` for every successfully audited line item.
3. WHEN a new Audit_Run begins, THE System SHALL query the SQLite price history to populate the Historical_Invoices data used by the Pricing_Agent.
4. THE System SHALL retain Historical_Invoices data for a minimum of 90 days.
5. IF the SQLite database file is inaccessible at startup, THEN THE System SHALL start in degraded mode with price anomaly detection and duplicate invoice detection disabled, and display a warning message to the user.

---

## Non-Functional Requirements

### NFR-1: Accessibility and Language

1. THE System SHALL display all user-facing text, labels, and error messages in English.
2. THE System SHALL support invoice input documents containing mixed English, Tamil, Hindi, and Telugu text.
3. THE System SHALL use WCAG 2.1 AA compliant colour contrast ratios for all text elements in the custom frontend.

### NFR-2: Security and Privacy

1. THE System SHALL NOT transmit invoice images or delivery photos to any external server other than the HuggingFace Space runtime.
2. THE System SHALL NOT store invoice images or delivery photos to persistent disk after an Audit_Run completes; only the structured Invoice_JSON and price history are persisted.
3. THE Agent_Trace published to HuggingFace Hub SHALL NOT contain raw invoice content, supplier pricing strategy data, or store owner personally identifiable information beyond the `audit_run_id`.

### NFR-3: Deployment

1. THE System SHALL be deployable as a HuggingFace Space using the `gradio` SDK.
2. THE System SHALL declare all Python dependencies with pinned versions in a `requirements.txt` file.
3. THE System SHALL download all GGUF and ONNX model files from HuggingFace Hub using the `huggingface_hub` library at Space startup, with no model files committed to the repository.

### NFR-4: Hackathon Constraints

1. THE total active parameter count across all models SHALL NOT exceed 32 billion.
2. THE System SHALL qualify for the Tiny Titan award by keeping the total active parameter count at or below 4 billion. (Current stack: MiniCPM-V 4.6 ≈ 1.3B + MiniCPM5-1B ≈ 1.08B + YOLO26n ≈ 0.0024B ≈ 2.38B total.)
3. THE System SHALL be submitted to the Hugging Face Build Small Hackathon 2026 Track 1: Backyard AI on or before June 15, 2026.

---

## Correctness Properties for Property-Based Testing

The following properties SHALL hold for all valid inputs. They are written as testable invariants suitable for property-based testing frameworks (e.g., Hypothesis).

### Property 1: No Hallucinated Reconciliation Items

**Type:** Invariant (no fabricated data)

For every `product_id` that appears as a key in the Reconciliation_Agent's output Anomaly_Flags of type `delivery_shortage`, that `product_id` MUST appear as a line item in the Normalised_Invoice that was input to the Reconciliation_Agent.

```
∀ flag ∈ leakage_report.anomaly_flags
  WHERE flag.type == "delivery_shortage":
    flag.product_id ∈ {item.product_id for item in normalised_invoice.items}
```

**Rationale:** The reconciliation output must be grounded in the parsed invoice. Any `product_id` appearing in shortage flags that was not in the invoice would indicate a hallucination or a data-pipeline bug.

---

### Property 2: Shortage Flag Completeness (If shortage, then flag)

**Type:** Invariant (conditional completeness)

For every line item in the Normalised_Invoice that has a non-null `product_id`, if `invoice_quantity > delivered_quantity` (where `delivered_quantity` defaults to 0 if the `product_id` is absent from the Delivery_Count_Map), then a `delivery_shortage` Anomaly_Flag MUST be present in the Leakage_Report for that `product_id`.

```
∀ item ∈ normalised_invoice.items
  WHERE item.product_id IS NOT NULL:
    delivered = delivery_count_map.get(item.product_id, 0)
    IF item.quantity > delivered:
      ∃ flag ∈ leakage_report.anomaly_flags
        WHERE flag.type == "delivery_shortage"
          AND flag.product_id == item.product_id
```

---

### Property 3: Shortage Flag Soundness (If flag, then shortage)

**Type:** Invariant (no false positives)

For every `delivery_shortage` Anomaly_Flag in the Leakage_Report, the corresponding Normalised_Invoice line item's `invoice_quantity` MUST be strictly greater than the corresponding `delivered_quantity` in the Delivery_Count_Map (defaulting to 0 if absent).

```
∀ flag ∈ leakage_report.anomaly_flags
  WHERE flag.type == "delivery_shortage":
    item = find(normalised_invoice.items, product_id=flag.product_id)
    delivered = delivery_count_map.get(flag.product_id, 0)
    item.quantity > delivered
```

**Rationale:** Together, Properties 2 and 3 form a biconditional: a shortage flag is raised if and only if the invoice quantity exceeds the delivered quantity.

---

### Property 4: Price Anomaly Trigger Condition

**Type:** Invariant (precise threshold enforcement)

A `price_anomaly` Anomaly_Flag MUST be present in the Leakage_Report for a line item if and only if `current_unit_price > max(historical_unit_prices_for_product_id) × Price_Anomaly_Threshold`.

```
∀ item ∈ normalised_invoice.items
  WHERE item.product_id IS NOT NULL
    AND historical_prices(item.product_id) IS NOT EMPTY:

  max_hist = max(historical_prices(item.product_id))
  threshold = Price_Anomaly_Threshold  # default 1.05

  # Forward direction: anomaly exists when condition is met
  IF item.unit_price > max_hist * threshold:
    ∃ flag ∈ leakage_report.anomaly_flags
      WHERE flag.type == "price_anomaly"
        AND flag.product_id == item.product_id

  # Reverse direction: no anomaly when condition is not met
  IF item.unit_price <= max_hist * threshold:
    ¬∃ flag ∈ leakage_report.anomaly_flags
      WHERE flag.type == "price_anomaly"
        AND flag.product_id == item.product_id
```

---

### Property 5: Duplicate Flag Trigger Condition

**Type:** Invariant (precise duplication detection)

A `duplicate_charge` Anomaly_Flag MUST be present in the Leakage_Report for a Duplicate_Key if and only if that Duplicate_Key `(product_id, quantity, unit_price)` appears two or more times in the Normalised_Invoice and `product_id` is not null.

```
∀ key = (product_id, quantity, unit_price)
  WHERE product_id IS NOT NULL:

  count = occurrences_of_key_in(normalised_invoice.items, key)

  IF count >= 2:
    ∃ flag ∈ leakage_report.anomaly_flags
      WHERE flag.type == "duplicate_charge"
        AND flag.product_id == key.product_id

  IF count < 2:
    ¬∃ flag ∈ leakage_report.anomaly_flags
      WHERE flag.type == "duplicate_charge"
        AND flag.product_id == key.product_id
```

---

### Property 6: Total Leakage Arithmetic Identity

**Type:** Invariant (arithmetic consistency)

The `total_leakage_inr` field in the Leakage_Report MUST equal the arithmetic sum of the individual ₹ amounts from all Anomaly_Flags in that report.

```
leakage_report.total_leakage_inr ==
  sum(flag.amount_inr for flag in leakage_report.anomaly_flags)
```

**Rationale:** This is an arithmetic identity that must hold regardless of how many flags are present or their types. It can be tested exhaustively with randomly generated flag lists.

---

### Property 7: Agent Trace Ordering and Completeness

**Type:** Invariant (pipeline ordering)

For every completed Audit_Run, the Agent_Trace MUST contain exactly one entry per agent in the pipeline, and the entries MUST appear in the canonical order: Invoice_Extractor, Product_Matcher, Pricing_Agent, Visual_Counter, Reconciliation_Agent, Savings_Agent.

```
EXPECTED_ORDER = [
  "Invoice_Extractor",
  "Product_Matcher",
  "Pricing_Agent",
  "Visual_Counter",
  "Reconciliation_Agent",
  "Savings_Agent"
]

agent_trace_names = [entry.agent_name for entry in agent_trace]
agent_trace_names == EXPECTED_ORDER
len(agent_trace) == 6
```

**Note:** When no delivery photos are uploaded, the Visual_Counter and Reconciliation_Agent entries SHALL still appear in the trace with empty input/output summaries.

---

### Property 8: Product Normalisation Round-Trip Consistency

**Type:** Round-trip / Idempotence

Applying the Product_Matcher to an already-normalised invoice (where `product_raw` values are already canonical FMCG_Catalog names) MUST produce the same `product_id` and `product_normalized` values as the original normalisation pass. The normalisation function is idempotent on canonical inputs.

```
∀ item ∈ normalised_invoice.items
  WHERE item.product_id IS NOT NULL:

  re_matched = product_matcher.normalize(item.product_normalized)
  re_matched.product_id == item.product_id
  re_matched.product_normalized == item.product_normalized
```

**Rationale:** A canonical product name passed back into the normaliser should yield the same canonical result — this catches drift between the FMCG catalog and the model's output vocabulary.

---

### Property 9: Shortage Value Arithmetic Correctness

**Type:** Metamorphic / Arithmetic identity

For every `delivery_shortage` Anomaly_Flag in the Leakage_Report, the `shortage_value` field MUST equal `shortage_quantity × unit_price`.

```
∀ flag ∈ leakage_report.anomaly_flags
  WHERE flag.type == "delivery_shortage":
    item = find(normalised_invoice.items, product_id=flag.product_id)
    flag.shortage_quantity == item.quantity - delivery_count_map.get(flag.product_id, 0)
    flag.shortage_value == flag.shortage_quantity * item.unit_price
```

---

### Property 10: No Hallucinated Product IDs from Product Matcher

**Type:** Invariant (output grounding)

For every line item produced by the Product_Matcher, the `product_id` MUST either be a valid identifier present in the FMCG_Catalog or be `null`. The Product_Matcher SHALL NOT produce a `product_id` value that does not exist in the FMCG_Catalog.

```
∀ item ∈ normalised_invoice.items:
  item.product_id IS NULL
  OR item.product_id ∈ fmcg_catalog.all_product_ids
```

**Rationale:** This is the critical anti-hallucination property for the normalisation step. A fabricated `product_id` would silently corrupt price history and reconciliation downstream.

---

## Out of Scope (Deferred Features)

The following features are explicitly excluded from this MVP and SHALL NOT be implemented for the hackathon submission:

- Expiry date detection from invoice or product images
- Dead stock or slow-moving inventory alerts
- Supplier trust score computation
- WhatsApp bot integration
- Multi-store analytics or cross-store comparison
- Demand forecasting
- Automated credit note generation
- Supplier negotiation insights

---

*Kirana Detective AI — Requirements v1.0 — Hugging Face Build Small Hackathon 2026*
