from __future__ import annotations

import difflib
import logging
import re
import time
import threading
from typing import List, Optional, Tuple

from models import InvoiceJSON, NormalisedInvoice, AgentTraceEntry
from catalog import FMCGCatalog
from tracer import make_trace_entry

logger = logging.getLogger(__name__)

AGENT_NAME = "Product_Matcher"
AGENT_VERSION = "1.0.0"
MODEL_REPO = "build-small-hackathon/minicpm5-1b-indian-fmcg-normalizer"

_TIMEOUT_SECONDS = 60

# IMPORTANT: this must match the prompt the MiniCPM5-1B model was fine-tuned on
# (see finetune/train_minicpm5_1b.py). The model outputs a plain canonical NAME,
# not a JSON product_id — feeding it the old "pick an id / return JSON" prompt made
# it ignore the instruction and echo the input, so every product came back unmatched.
_SYSTEM_PROMPT = (
    "You are an Indian FMCG product name normalizer. "
    "Given a raw product name from a distributor invoice, return ONLY the canonical product name. "
    "No explanation, no punctuation — just the canonical name."
)


def _build_llm_prompt(product_raw: str) -> str:
    return f'Invoice product name: "{product_raw}"'


# Minimum blended score (token-Jaccard + sequence ratio) to accept a fuzzy match.
# Tuned so near-misses like "Rin Detergent Bar 250g (pack 4)" resolve while
# unrelated products stay unmatched.
_FUZZY_THRESHOLD = 0.55


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()


def _tokens(text: str) -> set:
    return set(_norm(text).split())


class ProductMatcherAgent:
    def __init__(self, llm, catalog: FMCGCatalog) -> None:
        self._llm = llm
        self._catalog = catalog
        # (display_text, token_set, product_id) over every canonical name + alias.
        self._fuzzy_index: Optional[List[Tuple[str, set, str]]] = None

    # ── Fuzzy matching ─────────────────────────────────────────────────────────

    def _get_fuzzy_index(self) -> List[Tuple[str, set, str]]:
        if self._fuzzy_index is None:
            index: List[Tuple[str, set, str]] = []
            for pid in self._catalog.all_product_ids():
                entry = self._catalog.get_by_id(pid)
                if not entry:
                    continue
                for text in [entry.canonical_name, *entry.common_aliases]:
                    index.append((text, _tokens(text), pid))
            self._fuzzy_index = index
        return self._fuzzy_index

    def _fuzzy_match(self, query: str) -> Optional[str]:
        """Best catalog product_id for a near-miss name, or None below threshold."""
        q_norm = _norm(query)
        q_tokens = _tokens(query)
        if not q_tokens:
            return None
        best_pid, best_score = None, 0.0
        for text, t_tokens, pid in self._get_fuzzy_index():
            union = q_tokens | t_tokens
            jaccard = len(q_tokens & t_tokens) / len(union) if union else 0.0
            ratio = difflib.SequenceMatcher(None, q_norm, _norm(text)).ratio()
            score = 0.6 * jaccard + 0.4 * ratio
            if score > best_score:
                best_score, best_pid = score, pid
        return best_pid if best_score >= _FUZZY_THRESHOLD else None

    # ── Public API ─────────────────────────────────────────────────────────────

    def normalize_single(self, product_raw: str) -> Tuple[Optional[str], Optional[str]]:
        """Return (product_normalized, product_id). Both None if unmatched."""
        # Fast path: exact alias lookup
        pid = self._catalog.lookup_alias(product_raw)
        if pid:
            return self._resolve(pid, product_raw)

        # LLM path: model emits a plain canonical name → resolve via the catalog
        candidate: Optional[str] = None
        if self._llm is not None:
            try:
                response = self._llm.create_chat_completion(
                    messages=[
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": _build_llm_prompt(product_raw)},
                    ],
                    max_tokens=64,
                    temperature=0.0,
                )
                text = response["choices"][0]["message"]["content"].strip()
                candidate = text.splitlines()[0].strip().strip('".\'') if text else None
            except Exception as e:
                logger.warning("ProductMatcher LLM call failed for %r: %s", product_raw, e)

        if candidate:
            pid = self._catalog.lookup_alias(candidate)
            if pid:
                return self._resolve(pid, candidate)

        # Fuzzy fallback: try the model's normalized name, then the raw invoice name
        for query in (candidate, product_raw):
            if not query:
                continue
            pid = self._fuzzy_match(query)
            if pid:
                logger.info("ProductMatcher fuzzy-matched %r -> %s", product_raw, pid)
                return self._resolve(pid, query)

        return None, None

    def _resolve(self, pid: str, fallback_name: str) -> Tuple[str, str]:
        entry = self._catalog.get_by_id(pid)
        return (entry.canonical_name if entry else fallback_name), pid

    def normalize(
        self, invoice: InvoiceJSON, audit_run_id: str
    ) -> Tuple[NormalisedInvoice, AgentTraceEntry]:
        t_start = time.monotonic()
        unmatched: list[str] = []
        done = threading.Event()
        exception: list[Exception] = []

        def _run():
            try:
                for item in invoice.items:
                    if done.is_set():
                        # Timeout hit — mark remaining as unmatched
                        if item.product_id is None:
                            unmatched.append(item.product_raw)
                        continue
                    normalized, pid = self.normalize_single(item.product_raw)
                    item.product_normalized = normalized
                    item.product_id = pid
                    if pid is None:
                        unmatched.append(item.product_raw)
            except Exception as e:
                exception.append(e)

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        thread.join(timeout=_TIMEOUT_SECONDS)

        if thread.is_alive():
            done.set()
            logger.warning("ProductMatcher: timeout after %ds — some items unmatched", _TIMEOUT_SECONDS)
            # Collect items that were never processed
            for item in invoice.items:
                if item.product_id is None and item.product_raw not in unmatched:
                    unmatched.append(item.product_raw)
        elif exception:
            raise exception[0]

        invoice.unmatched_products = unmatched

        t_end = time.monotonic()
        n_items = len(invoice.items)
        n_unmatched = len(unmatched)

        trace = make_trace_entry(
            agent_name=AGENT_NAME,
            agent_version=AGENT_VERSION,
            audit_run_id=audit_run_id,
            t_start=t_start,
            t_end=t_end,
            input_summary=f"{n_items} items to normalize",
            output_summary=f"{n_items} items; {n_unmatched} unmatched",
        )
        return invoice, trace
