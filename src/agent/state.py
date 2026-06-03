"""
Agent state — carries everything between loop iterations.

Fields:
  patient         ingested PatientData object
  step            current iteration count (hard cap enforced by loop)
  extracted       sections filled so far — each field is {value, source, confidence}
  flags           list of {section, reason, severity} raised by tools
  pending_tasks   what the agent still needs to resolve this run
  trace           one entry per step: {step, reasoning, tool, input, output, next}
  done            set to True by agent when all required sections are resolved
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.ingestion.data_ingestion import PatientData

# Every extracted field follows this shape
def _missing_field(reason: str = "not yet searched") -> Dict:
    return {"value": None, "source": None, "confidence": "MISSING", "note": reason}


@dataclass
class ExtractedSummary:
    """Structured discharge summary built up section by section."""

    # Demographics
    patient_name:      Dict = field(default_factory=lambda: _missing_field())
    dob:               Dict = field(default_factory=lambda: _missing_field())
    admission_date:    Dict = field(default_factory=lambda: _missing_field())
    discharge_date:    Dict = field(default_factory=lambda: _missing_field())

    # Diagnoses
    principal_diagnosis:   Dict = field(default_factory=lambda: _missing_field())
    secondary_diagnoses:   Dict = field(default_factory=lambda: _missing_field())

    # Clinical
    hospital_course:   Dict = field(default_factory=lambda: _missing_field())
    procedures:        Dict = field(default_factory=lambda: _missing_field())
    allergies:         Dict = field(default_factory=lambda: _missing_field())
    discharge_condition: Dict = field(default_factory=lambda: _missing_field())

    # Medications
    medications_admission: Dict = field(default_factory=lambda: _missing_field())
    medications_discharge: Dict = field(default_factory=lambda: _missing_field())
    medication_changes:    Dict = field(default_factory=lambda: _missing_field())

    # Results & follow-up
    lab_results:       Dict = field(default_factory=lambda: _missing_field())
    pending_results:   Dict = field(default_factory=lambda: _missing_field())
    followup:          Dict = field(default_factory=lambda: _missing_field())

    def set_field(self, name: str, value: Any, source: str, confidence: str = "HIGH", note: str = "") -> None:
        """Write an extracted value to a named field."""
        setattr(self, name, {
            "value": value,
            "source": source,
            "confidence": confidence,
            "note": note,
        })

    def mark_missing(self, name: str, reason: str) -> None:
        """Explicitly mark a field as missing after searching."""
        setattr(self, name, {
            "value": f"[MISSING — FLAG FOR CLINICIAN REVIEW] {reason}",
            "source": None,
            "confidence": "MISSING",
            "note": reason,
        })

    def mark_pending(self, name: str, source: str, note: str = "") -> None:
        """Mark a field as pending (documented as such in source)."""
        setattr(self, name, {
            "value": "[PENDING — CLINICIAN REVIEW REQUIRED]",
            "source": source,
            "confidence": "PENDING",
            "note": note,
        })

    def required_fields(self) -> List[str]:
        return [
            "patient_name", "dob", "admission_date", "discharge_date",
            "principal_diagnosis", "secondary_diagnoses",
            "hospital_course", "procedures", "allergies", "discharge_condition",
            "medications_admission", "medications_discharge", "medication_changes",
            "lab_results", "pending_results", "followup",
        ]

    def unresolved(self) -> List[str]:
        """Return fields still at MISSING confidence (not yet searched)."""
        return [
            name for name in self.required_fields()
            if getattr(self, name).get("confidence") == "MISSING"
            and getattr(self, name).get("note") == "not yet searched"
        ]

    def to_dict(self) -> Dict:
        return {name: getattr(self, name) for name in self.required_fields()}


@dataclass
class AgentState:
    patient:       "PatientData"
    extracted:     ExtractedSummary      = field(default_factory=ExtractedSummary)
    flags:         List[Dict]            = field(default_factory=list)
    pending_tasks: List[str]             = field(default_factory=list)
    trace:         List[Dict]            = field(default_factory=list)
    step:          int                   = 0
    done:          bool                  = False

    def log_step(self, reasoning: str, tool: str, input: Any, output: Any, next_decision: str) -> None:
        self.trace.append({
            "step":          self.step,
            "reasoning":     reasoning,
            "tool":          tool,
            "input":         input,
            "output":        str(output)[:500],  # cap trace line length
            "next_decision": next_decision,
        })

    def critical_flags(self) -> List[Dict]:
        return [f for f in self.flags if f.get("severity") == "critical"]

    def has_unresolved_tasks(self) -> bool:
        return bool(self.pending_tasks) or bool(self.extracted.unresolved())

    def to_dict(self) -> Dict:
        return {
            "patient_id":    self.patient.patient_id,
            "steps_taken":   self.step,
            "done":          self.done,
            "flags":         self.flags,
            "pending_tasks": self.pending_tasks,
            "extracted":     self.extracted.to_dict(),
        }
