"""
Agent loop — ReAct-style reasoning over patient documents.

Each iteration:
  1. Build context from current state
  2. Call GPT-4o with tool definitions → get reasoning + tool choice
  3. Execute the chosen tool
  4. Update state, log trace
  5. Repeat until done or step cap hit
"""

import json
import logging
import os
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from openai import OpenAI, APIError, RateLimitError, APIConnectionError

from .state import AgentState
from src.tools import (
    get_chunks, search_pages, get_page,
    flag_for_review, resolve_conflict,
    set_field, mark_missing, mark_pending,
    request_vision,
    check_drug_interactions,
)

load_dotenv()
logger = logging.getLogger(__name__)

MAX_STEPS = 20
MODEL = "gpt-4o"

# ── Tool definitions for GPT function-calling ─────────────────────────────────

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_chunks",
            "description": "Retrieve all extracted text chunks for a clinical section. Use this first when starting a new section.",
            "parameters": {
                "type": "object",
                "properties": {
                    "section": {
                        "type": "string",
                        "enum": [
                            "demographics", "admission", "diagnoses", "labs",
                            "medications_admission", "medications_discharge",
                            "procedures", "allergies", "hospital_course", "discharge_summary"
                        ],
                        "description": "The clinical section to retrieve."
                    }
                },
                "required": ["section"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_pages",
            "description": "Search all pages for specific keywords. Use when get_chunks returns not_found or you need to cross-reference.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of keywords to search for (case-insensitive)."
                    }
                },
                "required": ["keywords"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_page",
            "description": "Retrieve raw content of a specific page by number. Use when you know exactly which page contains information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "page_num": {
                        "type": "integer",
                        "description": "0-indexed page number."
                    }
                },
                "required": ["page_num"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "flag_for_review",
            "description": "Flag a section for clinician review. Use for missing data, medication gaps, safety concerns, or anything that cannot be resolved from documents alone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "section": {"type": "string", "description": "Discharge summary section this flag belongs to."},
                    "reason": {"type": "string", "description": "Clear explanation of what needs review and why."},
                    "severity": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "critical"],
                        "description": "low=informational, medium=should review, high=must review, critical=patient safety."
                    }
                },
                "required": ["section", "reason", "severity"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "resolve_conflict",
            "description": "Document a conflict between two sources. NEVER picks a side — surfaces both for the clinician.",
            "parameters": {
                "type": "object",
                "properties": {
                    "section": {"type": "string"},
                    "source_a": {"type": "string", "description": "First account with page reference."},
                    "source_b": {"type": "string", "description": "Second account with page reference."},
                    "reason": {"type": "string", "description": "Brief description of the conflict."}
                },
                "required": ["section", "source_a", "source_b"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_drug_interactions",
            "description": "Check discharge medications against patient conditions for safety interactions. Call this after discharge medications are extracted.",
            "parameters": {
                "type": "object",
                "properties": {
                    "drugs": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of discharge medication names."
                    },
                    "conditions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of active diagnoses and conditions."
                    }
                },
                "required": ["drugs", "conditions"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "set_field",
            "description": "Write an extracted clinical value to the discharge summary. Call this as soon as you find a value in the documents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "field": {
                        "type": "string",
                        "enum": [
                            "patient_name", "dob", "admission_date", "discharge_date",
                            "principal_diagnosis", "secondary_diagnoses",
                            "hospital_course", "procedures", "allergies",
                            "discharge_condition", "medications_admission",
                            "medications_discharge", "medication_changes",
                            "lab_results", "pending_results", "followup"
                        ]
                    },
                    "value": {"type": "string", "description": "Extracted value — quote directly from source documents."},
                    "source": {"type": "string", "description": "Page number or section (e.g. 'page 0', 'labs chunk page 5')."},
                    "confidence": {
                        "type": "string",
                        "enum": ["HIGH", "MEDIUM"],
                        "description": "HIGH if clearly readable, MEDIUM if partially legible."
                    }
                },
                "required": ["field", "value", "source"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "mark_missing",
            "description": "Mark a field as missing after searching. Use when the information is genuinely absent from all documents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "field": {"type": "string"},
                    "reason": {"type": "string", "description": "Where you searched and why it wasn't found."}
                },
                "required": ["field", "reason"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "mark_pending",
            "description": "Mark a field as pending — use when the document explicitly says a result or information is awaited.",
            "parameters": {
                "type": "object",
                "properties": {
                    "field": {"type": "string"},
                    "source": {"type": "string", "description": "Page/section where pending status is documented."},
                    "note": {"type": "string", "description": "Details about what is pending (e.g. 'Urine C&S report awaited')."}
                },
                "required": ["field", "source"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "request_vision",
            "description": "Send one or more pages through GPT-4o Vision for deeper extraction. Use when a page is listed as rich_text or minimal_text and you suspect it contains important clinical data (handwritten charts, embedded images, lab reports). Do NOT call on pages already listed as vision — they are already processed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "page_nums": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "List of 0-indexed page numbers to send to Vision. Can be a single page [5] or multiple [5, 6, 7]."
                    }
                },
                "required": ["page_nums"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Signal that all required sections have been addressed and the discharge summary is ready for compilation. Only call this when every required field is either filled, marked missing, or marked pending.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "One-sentence summary of what was found and what was flagged."
                    }
                },
                "required": ["summary"]
            }
        }
    },
]

# ── System prompt ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a clinical discharge summary agent. Your job is to extract information from patient documents and produce a structured discharge summary draft for clinician review.

STRICT RULES — violating these is a patient safety failure:
1. NEVER invent, infer, or guess a clinical fact. If it is not in the documents, mark it MISSING.
2. NEVER silently resolve a conflict. If two sources disagree, call resolve_conflict().
3. NEVER ignore a pending result. If a document says "report awaited", mark it PENDING.
4. ALWAYS flag medication changes with no documented reason using flag_for_review(severity=high).
5. ALWAYS call check_drug_interactions() before calling finish().
6. ALWAYS check visual_elements on every chunk/page result. If a visual element has clinical_relevance=high and extractable=false, call flag_for_review(severity=high) — a clinician must review the original image.

WORKFLOW:
Step 1 — Call get_chunks() for ALL sections in parallel. READ the returned content to extract field values directly.
Step 2 — Write all found values with set_field(). Mark pending with mark_pending(). For missing fields, search_pages() with specific terms.
Step 3 — If a field is still missing and context shows minimal_text pages in a relevant section, call request_vision([page_nums]) to get deeper extraction. Use the returned content to extract values.
Step 4 — Only use get_page() if you need a specific page not covered by chunks or Vision.
Step 5 — Call check_drug_interactions() once discharge medications are known.
Step 6 — Call finish() once all fields are filled, marked MISSING, or marked PENDING.

WHEN TO USE request_vision:
- A chunk returned minimal or garbled content (handwritten chart, embedded image)
- A field is missing and the context shows that section has minimal_text pages
- A visual_element is present with clinical_relevance=high but text extraction was poor
- NEVER call on pages already listed under "vision" — they are already processed
- NEVER call on pages listed as "unreadable" — they were already refused

VISUAL ELEMENTS — when a chunk or page result includes visual_elements:
- Read the type and description — they contain clinical information extracted from the image
- If clinical_relevance=high and extractable=true — the values are already in text_content, use them
- If clinical_relevance=high and extractable=false — call flag_for_review(severity=high) with the element description as reason. The clinician must review the original image.
- If clinical_relevance=medium/low and extractable=false — call flag_for_review(severity=low)

Section → get_chunks() mapping:
  patient_name, dob, admission_date, discharge_date  →  "demographics"
  principal_diagnosis, secondary_diagnoses           →  "diagnoses"
  medications_admission                              →  "medications_admission"
  medications_discharge                              →  "medications_discharge"
  lab_results, pending_results                       →  "labs"
  procedures                                         →  "procedures"
  hospital_course                                    →  "hospital_course"
  allergies                                          →  "allergies"
  discharge_condition, followup                      →  "discharge_summary"

IMPORTANT RULES FOR WRITING VALUES:
- After reading chunk/page content, IMMEDIATELY call set_field() for every value you find.
- If a field is absent after searching, call mark_missing() — do NOT leave it unset.
- If a document says a result is awaited, call mark_pending() — do NOT leave it unset.
- Call set_field() in parallel with other tools when possible to save steps.
- Do NOT call get_page() to re-read pages whose content you already have in chunks.

CONFLICT DETECTION — check these explicitly:
- Compare diagnoses in "admission" chunks (cover page) vs "diagnoses" chunks (inpatient notes). If they differ, call resolve_conflict().
- Compare medications_admission vs medications_discharge. Then ALWAYS call set_field(field="medication_changes", ...) with one of:
  * The list of changes if documented (e.g. "Insulin stopped — no reason documented; Oflox TZ added")
  * "[RECONCILIATION REQUIRED] Admission meds: X. Discharge meds: Y. Changes undocumented." if reason is missing
  * After set_field, also call flag_for_review(section="medication_changes", severity="high") for any undocumented change
- If medications_discharge chunk is not_found, also check "admission" and "demographics" chunks — discharge advice is sometimes filed on the first pages.

You have a maximum of {max_steps} steps. Be efficient.

OUTPUT FORMAT for extracted fields (include in your reasoning):
  EXTRACTED: <field_name> = <value> | source: <page/section> | confidence: HIGH/MEDIUM/PENDING/MISSING

Required sections: patient_name, dob, admission_date, discharge_date, principal_diagnosis,
secondary_diagnoses, hospital_course, procedures, allergies, discharge_condition,
medications_admission, medications_discharge, medication_changes, lab_results, pending_results, followup
""".format(max_steps=MAX_STEPS)


# ── Tool dispatcher ────────────────────────────────────────────────────────────

def _dispatch(tool_name: str, args: Dict, state: AgentState) -> Any:
    """Execute a tool call and return its ToolResult."""
    p = state.patient
    try:
        if tool_name == "get_chunks":
            return get_chunks(p, args["section"])
        elif tool_name == "search_pages":
            return search_pages(p, args["keywords"])
        elif tool_name == "get_page":
            return get_page(p, args["page_num"])
        elif tool_name == "flag_for_review":
            return flag_for_review(state, args["section"], args["reason"], args.get("severity", "medium"))
        elif tool_name == "resolve_conflict":
            result = resolve_conflict(state, args["section"], args["source_a"], args["source_b"])
            if args["section"] == "medication_changes":
                src_a = args["source_a"][:120]
                src_b = args["source_b"][:120]
                set_field(
                    state,
                    "medication_changes",
                    f"[RECONCILIATION REQUIRED] Admission: {src_a} | Discharge: {src_b} | Reason for changes not documented.",
                    source="auto-reconciliation from resolve_conflict",
                    confidence="MEDIUM",
                )
            return result
        elif tool_name == "set_field":
            return set_field(state, args["field"], args["value"], args["source"], args.get("confidence", "HIGH"))
        elif tool_name == "mark_missing":
            return mark_missing(state, args["field"], args["reason"])
        elif tool_name == "mark_pending":
            return mark_pending(state, args["field"], args["source"], args.get("note", ""))
        elif tool_name == "request_vision":
            return request_vision(p, state, args["page_nums"])
        elif tool_name == "check_drug_interactions":
            return check_drug_interactions(args["drugs"], args["conditions"])
        elif tool_name == "finish":
            from src.tools.base import ok as _ok, error as _err
            not_searched = state.extracted.unresolved()
            if not_searched:
                return _err(
                    f"Cannot finish — {len(not_searched)} field(s) were never searched: {not_searched}. Call mark_missing() or set_field() for each before calling finish()."
                )
            return _ok(None, args.get("summary", "done"))
        else:
            logger.warning("Unknown tool: %s", tool_name)
            from src.tools.base import error as _error
            return _error(f"Unknown tool: {tool_name}")
    except Exception as e:
        logger.error("Tool dispatch error [%s]: %s", tool_name, e)
        return {"code": 6, "msg": f"Tool error: {e}", "data": None}


def _result_to_str(result: Any) -> str:
    """
    Serialise a tool result for the GPT message history.
    Per-chunk content is capped at 3000 chars so the model can read it;
    total payload is capped at 12000 chars to avoid token bloat across many chunks.
    """
    def _trim_chunks(obj: Any, per_chunk: int = 3000, total_cap: int = 12000) -> Any:
        if not isinstance(obj, list):
            return obj
        trimmed = []
        total = 0
        for item in obj:
            if isinstance(item, dict) and "content" in item:
                c = item["content"]
                if len(c) > per_chunk:
                    c = c[:per_chunk] + "…"
                item = {**item, "content": c}
            total += len(str(item))
            if total > total_cap:
                trimmed.append({"note": f"[{len(obj) - len(trimmed)} more chunks truncated to fit context]"})
                break
            trimmed.append(item)
        return trimmed

    if hasattr(result, "code"):
        return json.dumps({"code": result.code, "msg": result.msg, "data": _trim_chunks(result.data)}, default=str)
    return json.dumps(result, default=str)


# ── State context builder ──────────────────────────────────────────────────────

def _build_context(state: AgentState) -> str:
    """Summarise current state for the agent prompt."""
    unresolved = state.extracted.unresolved()
    filled = [
        f for f in state.extracted.required_fields()
        if f not in unresolved
    ]
    flags_summary = [
        f"[{f['severity'].upper()}] {f['section']}: {f['reason'][:80]}"
        for f in state.flags
    ]

    page_methods: Dict[str, list] = {}
    for page_num, meta in state.patient.page_meta.items():
        m = meta.get("method", "unknown")
        page_methods.setdefault(m, []).append(page_num)

    vision_pages = sorted(page_methods.get("vision", []))
    rich_pages = sorted(page_methods.get("rich_text", []))
    minimal_pages = sorted(page_methods.get("minimal_text", []))
    unreadable_pages = sorted(
        page_methods.get("vision_refused", []) +
        page_methods.get("unreadable", []) +
        page_methods.get("error", [])
    )

    minimal_annotated = [
        f"({p}?)" for p in minimal_pages
    ]

    unreadable_note = (
        f"UNREADABLE pages (do NOT call mark_missing — call flag_for_review): {unreadable_pages}"
        if unreadable_pages else "No unreadable pages."
    )

    needs_visual_review = []
    for c in state.patient.chunks:
        for el in c.get("visual_elements", []):
            if el.get("clinical_relevance") == "high" and not el.get("extractable", True):
                needs_visual_review.append(f"page {el.get('page_num', '?')} {el.get('type', '')} — {el.get('description', '')}")

    visual_note = (
        f"UNEXTRACTABLE HIGH-RELEVANCE VISUALS (flag_for_review required): {needs_visual_review}"
        if needs_visual_review else ""
    )

    return (
        f"Step {state.step}/{MAX_STEPS}\n"
        f"Filled fields ({len(filled)}): {filled}\n"
        f"Unresolved fields ({len(unresolved)}): {unresolved}\n"
        f"Flags raised ({len(state.flags)}): {flags_summary}\n"
        f"Pages by extraction method:\n  vision — already processed, do NOT re-request: {vision_pages}\n"
        f"  rich_text — pdfplumber good text: {rich_pages}\n"
        f"  minimal_text — sparse, may have images, consider request_vision: {minimal_annotated}\n"
        f"  {unreadable_note}\n"
        f"{visual_note}\n"
        f"Sections in chunks: {list({c['section'] for c in state.patient.chunks})}\n"
    )


# ── Main loop ──────────────────────────────────────────────────────────────────

def run_agent(state: AgentState) -> AgentState:
    """
    Run the discharge summary agent loop.

    Args:
        state: Initialised AgentState with ingested patient data

    Returns:
        Updated AgentState with extracted summary, flags, and trace
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    logger.info("Agent starting for patient %s", state.patient.patient_id)

    while state.step < MAX_STEPS and not state.done:
        state.step += 1
        logger.info("── Step %d/%d ──", state.step, MAX_STEPS)

        # Inject current state context as a user turn
        context_msg = f"Current state:\n{_build_context(state)}\n\nWhat do you do next?"
        messages.append({"role": "user", "content": context_msg})

        # Call GPT-4o
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                tool_choice="required",
                temperature=0,
            )
        except (RateLimitError, APIConnectionError) as e:
            logger.warning("API transient error on step %d: %s — retrying once", state.step, e)
            try:
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    tools=TOOL_DEFINITIONS,
                    tool_choice="required",
                    temperature=0,
                )
            except Exception as retry_err:
                logger.error("Retry failed: %s", retry_err)
                state.log_step("API retry failed", "none", context_msg, str(retry_err), "abort step")
                break
        except APIError as e:
            logger.error("API error on step %d: %s", state.step, e)
            state.log_step("API error", "none", context_msg, str(e), "abort step")
            break

        msg = response.choices[0].message
        reasoning = msg.content or ""

        # Must have a tool call (tool_choice=required ensures this)
        if not msg.tool_calls:
            logger.warning("Step %d: no tool call returned despite tool_choice=required", state.step)
            # Append a placeholder so history stays valid for next turn
            messages.append({"role": "assistant", "content": reasoning or "no tool call"})
            break

        # Append assistant turn as explicit dict — must include ALL tool_calls
        messages.append({
            "role": "assistant",
            "content": reasoning,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ],
        })

        # Execute ALL tool calls returned — API requires a response for each
        finish_called = False
        last_result = None
        last_tool_name = None

        for tool_call in msg.tool_calls:
            tool_name = tool_call.function.name

            try:
                tool_args = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError as e:
                logger.error("Failed to parse tool args for %s: %s", tool_name, e)
                messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": f"error: {e}"})
                continue

            logger.info("Step %d: tool=%s args=%s", state.step, tool_name, tool_args)

            result = _dispatch(tool_name, tool_args, state)
            result_str = _result_to_str(result)

            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": result_str})

            result_code = result.code if hasattr(result, "code") else result.get("code", 0)
            next_decision = {
                0: "continue — data found",
                1: "mark field missing — not in documents",
                2: "continue with caution — partial data",
                3: "flag conflict — do not pick a side",
                4: "mark pending — documented as awaited",
                5: "flagged — escalate to clinician",
                6: "tool error — retry or skip",
            }.get(result_code, "continue")

            state.log_step(reasoning, tool_name, tool_args, result_str, next_decision)

            last_result = result
            last_tool_name = tool_name

            if tool_name == "finish":
                finish_called = True

        if finish_called:
            logger.info("Agent called finish at step %d", state.step)
            state.done = True
            break

    if not state.done:
        logger.warning("Agent hit step cap (%d) without finishing — partial summary", MAX_STEPS)
        flag_for_review(
            state,
            section="general",
            reason=f"Agent reached step cap ({MAX_STEPS}) without completing all sections. Partial summary — clinician must review all MISSING fields.",
            severity="high",
        )

    logger.info("Agent done. Steps=%d flags=%d", state.step, len(state.flags))
    return state
