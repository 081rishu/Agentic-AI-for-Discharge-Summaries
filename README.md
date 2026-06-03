# Clinical Discharge Summary Agent

An agentic AI system that reads raw patient source notes (PDFs) and produces structured, clinically safe discharge summary drafts for clinician review.

---

## Quick Start

```bash
# 1. Clone and install
pip install -r requirements.txt

# Install poppler (required by pdf2image)
# Ubuntu/Debian: sudo apt-get install poppler-utils
# macOS:         brew install poppler

# 2. Set API key
cp .env.example .env
# Edit .env and add your OpenAI API key

# 3. Run on a single patient
python main.py --pdf "data/patient 2.pdf"

# 4. Run on all patients in a folder (batch mode)
python main.py --data-dir data/

# 5. Force fresh run (ignore cache)
python main.py --data-dir data/ --no-cache
```

### Output per patient
```
output/<patient_id>/
    patient_<id>_discharge_summary.md   ← structured draft for clinician
    patient_<id>_trace.jsonl            ← step-by-step agent trace
    state.json                          ← full state snapshot
    cache/                              ← cached page extractions
    images/                             ← cropped visual elements + full pages
```

---

## Architecture

### Part 1: Ingestion Pipeline (runs before agent)

```
PDF
 │
 ├─ Pass 1: pdfplumber on ALL pages (fast, no API)
 │          → buckets: rich / minimal / empty
 │
 ├─ Pass 2: GPT-4o Vision on minimal + empty pages only
 │          Two-turn approach per page:
 │            Turn 1 — reasoning: describe page, check for blank templates,
 │                               decide extractable vs unextractable per element
 │            Turn 2 — structured JSON: text_content, visual_elements with
 │                               bbox, type, clinical_relevance, extractable
 │          Hard rules: ecg_strip, ultrasound, vitals_graph, body_diagram
 │                      always extractable=false regardless of model output
 │
 ├─ Merge: best text per page, flags for unreadable content
 │
 ├─ Pass 3: GPT-4o-mini classifies each page into clinical section
 │          (demographics, diagnoses, labs, medications_admission, etc.)
 │          Batched 10 pages per call, cached after first run
 │
 └─ Chunking: each page → chunk with section, method, visual_elements, image paths
```

All extractions are cached locally — subsequent runs are near-instant.

### Part 2: Agent Loop (ReAct, max 20 steps)

```
while step < 20 and not done:
    1. Build context: filled fields, unresolved fields, page method map,
                      unreadable pages, unextractable visual elements
    2. GPT-4o reasons and picks tools (multiple per step in parallel)
    3. Execute all tool calls, append results to message history
    4. Log trace entry
    5. Check for finish signal
```

**Available tools (11 total):**

| Category | Tool | Purpose |
|----------|------|---------|
| Retrieval | `get_chunks(section)` | Pull classified chunks for a clinical section |
| | `search_pages(keywords)` | Keyword scan across all pages |
| | `get_page(page_num)` | Fetch specific page with method + visual metadata |
| | `request_vision(page_nums)` | Escalate pdfplumber-only pages to Vision on demand |
| Extraction | `set_field(field, value, source)` | Write extracted value to summary state |
| | `mark_missing(field, reason)` | Explicitly mark field absent after searching |
| | `mark_pending(field, source, note)` | Mark field as awaited in source documents |
| Flagging | `flag_for_review(section, reason, severity)` | Raise clinician flag (low/medium/high/critical) |
| | `resolve_conflict(section, source_a, source_b)` | Document contradictory sources |
| External | `check_drug_interactions(drugs, conditions)` | Mocked safety checker |
| Control | `finish(summary)` | Signal loop complete |

### Part 3: Compiler

Takes completed `AgentState` and renders:
- **Markdown summary** with all 16 required fields, visual crops embedded inline, unreadable page images in appendix
- **JSONL trace** — one line per tool call: `{step, reasoning, tool, input, output, next_decision}`
- **State JSON** — full snapshot including all flags and sources

---

## No-Fabrication Guardrail

Every field in the output has exactly one of three states:

| State | Meaning | How set |
|-------|---------|---------|
| `HIGH/MEDIUM + source` | Directly extracted from document | `set_field()` |
| `MISSING` | Searched, genuinely absent | `mark_missing()` |
| `PENDING` | Documented as awaited in source | `mark_pending()` |

**Hard blocks:**
- `set_field()` rejects placeholder values (`"MISSING"`, `"N/A"`, `"NONE"`)
- `set_field()` rejects `confidence=MISSING` or `confidence=PENDING`
- `finish()` is blocked if any required field is still "not yet searched" — agent must explicitly address every field
- Blank/template pages detected by the Vision reasoning turn and `text_content` discarded — prevents hallucination from empty form fields

---

## Handling Failures and Conflicts

**PDF extraction failures:**
- Vision content filter refusals → fallback to pdfplumber, page marked `vision_refused`
- Non-JSON Vision responses → raw text stored as fallback content, page flagged
- All unreadable pages stored as `unreadable` chunks — never silently skipped

**Missing data:**
- `mark_missing()` automatically adds a medium flag if unreadable pages exist that may contain the data
- Agent context shows unreadable pages every step — prevents false `mark_missing` on potentially-available data

**Conflicts:**
- `resolve_conflict()` preserves both sources and raises a CRITICAL flag — never picks a side
- Medication reconciliation: any admission drug absent from discharge with no documented reason → HIGH flag

**Iteration safety:**
- Hard cap at 20 steps — if hit, partial summary flagged HIGH for clinician review

---

## Limitations

1. **Patient name/DOB unavailable** — this synthetic PDF does not include identifiable demographics on any extracted page. The system correctly marks these as MISSING with unreadable page caveats.

2. **Non-JSON Vision responses** — 1-3% of pages produce malformed JSON from the extraction turn despite `response_format=json_object`. These fall back to raw text with a manual review flag.

3. **Admission date confidence** — the agent sometimes picks a date from an auxiliary chunk rather than a dedicated demographics field. Source is always cited; clinician verification expected.

4. **Drug interaction checker is mocked** — covers a hardcoded rule set for the known patient profile. In production this would call a formulary API.

5. **Single-patient PDF format assumed** — the pipeline is designed for one patient per PDF. Multi-patient PDFs would need a splitting step.

6. **No learning loop (Part 2)** — not implemented. With more time, a contextual bandit over prompt/template strategies rewarded by reduced edit distance would be the approach, with a simulated reviewer applying consistent edits to generate training pairs.

---

## What I Would Do With More Time

- **Part 2 learning loop** — simulated reviewer + edit-distance reward signal + prompt-strategy bandit
- **Parallel Vision processing** — currently sequential; async would cut ingestion time by ~5x
- **Smarter admission date extraction** — dedicated demographics pass before section classification
- **Real drug interaction API** — replace mocked rules with a formulary service
- **Multi-patient PDF support** — page boundary detection to split combined records
- **Confidence calibration** — Vision extraction confidence currently self-reported; a cross-check pass comparing Vision vs pdfplumber on text-layer pages would give a better signal

---

## Project Structure

```
├── main.py                          ← entry point (single or batch mode)
├── requirements.txt
├── .env.example
├── data/                            ← patient PDFs
├── output/                          ← generated summaries, traces, images
└── src/
    ├── ingestion/                   ← pre-processing pipeline
    │   ├── pdf_processor/
    │   │   ├── pass1_plumber.py     ← full pdfplumber scan, bucket pages
    │   │   ├── pass2_vision.py      ← two-turn Vision extraction
    │   │   ├── merger.py            ← combine passes, flag unreadable
    │   │   ├── classifier.py        ← GPT-4o-mini section classification
    │   │   ├── image_saver.py       ← crop visual elements, save PNGs
    │   │   └── cache.py             ← per-page JSON cache
    │   └── data_ingestion.py        ← orchestrates pipeline, produces PatientData
    ├── agent/
    │   ├── state.py                 ← AgentState, ExtractedSummary, field lifecycle
    │   └── loop.py                  ← ReAct loop, tool dispatcher, GPT-4o reasoning
    ├── tools/
    │   ├── base.py                  ← ToolResult contract (ok/missing/pending/flagged/error)
    │   ├── retrieval.py             ← get_chunks, search_pages, get_page
    │   ├── extraction.py            ← set_field, mark_missing, mark_pending
    │   ├── flagging.py              ← flag_for_review, resolve_conflict
    │   ├── vision_escalation.py     ← request_vision (agent-triggered)
    │   └── external/
    │       └── drug_interactions.py ← mocked drug safety checker
    └── compiler/
        └── summary.py               ← renders markdown summary + JSONL trace
```
