"""Core domain models with strict separation between public state and hidden truth."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SuspectProfile:
    """Publicly observable suspect profile."""

    id: str
    name: str
    role: str
    personality: str
    background: str
    motive: str
    relationships: dict[str, str]
    public_alibi: str


@dataclass(frozen=True)
class StatementClaim:
    """A specific claim made by a suspect during interrogation."""

    id: str
    suspect_id: str
    topic: str
    claim_text: str
    truthful: bool
    contradicted_by_evidence_id: str | None = None
    reveals_if_pressed: str = ""
    confront_reaction: str = ""


@dataclass(frozen=True)
class SuspectPrivateState:
    """Hidden suspect state; never exposed directly to detective AI agents."""

    suspect_id: str
    is_culprit: bool
    secret: str
    secret_is_crime_related: bool
    knowledge_items: list[str]
    pressure_threshold: int = 2
    claims: list[StatementClaim] = field(default_factory=list)


@dataclass(frozen=True)
class Location:
    """An investigable location in a case."""

    id: str
    name: str
    description: str
    evidence_ids: list[str]
    ambient_note: str = ""


@dataclass(frozen=True)
class Evidence:
    """A piece of evidence discoverable at a location."""

    id: str
    name: str
    location_id: str
    category: str  # physical, digital, documentary, forensic, testimonial
    summary: str
    examination_detail: str
    reliability: float  # 0.0 to 1.0
    relevance_weight: float  # 0.0 to 1.0
    implicated_suspect_ids: list[str] = field(default_factory=list)
    exonerated_suspect_ids: list[str] = field(default_factory=list)
    contradicts_claim_ids: list[str] = field(default_factory=list)
    is_red_herring: bool = False


@dataclass(frozen=True)
class PublicCaseInfo:
    """Observable case information available to human and AI detectives."""

    case_id: str
    title: str
    setting: str
    crime_summary: str
    victim_or_target: str
    suspects: list[SuspectProfile]
    locations: list[Location]
    evidence_catalog: dict[str, Evidence]


@dataclass(frozen=True)
class CaseTruth:
    """Hidden ground truth for a case; strictly isolated from detective AI agents."""

    case_id: str
    culprit_id: str
    true_method: str
    true_timeline: list[str]
    solution_summary: str
    suspect_privates: dict[str, SuspectPrivateState]


@dataclass(frozen=True)
class CaseBundle:
    """Complete case containing both public info and hidden truth."""

    public: PublicCaseInfo
    truth: CaseTruth


@dataclass
class ContradictionRecord:
    """A detected contradiction between evidence and a suspect statement."""

    evidence_id: str
    suspect_id: str
    claim_id: str
    description: str
    severity: float = 1.0


@dataclass
class InvestigationLogEntry:
    """Chronological record of an action taken in the investigation."""

    turn: int
    actor: str  # "player", "rival_ai", "detective_ai", "system"
    action_type: str
    summary: str
    details: str = ""


@dataclass
class DetectiveObservation:
    """Strictly observable state passed to Baseline and Improved Detective AI."""

    case: PublicCaseInfo
    turn: int
    max_turns: int
    searched_locations: set[str] = field(default_factory=set)
    discovered_evidence: set[str] = field(default_factory=set)
    examined_evidence: set[str] = field(default_factory=set)
    revealed_claims: dict[str, list[StatementClaim]] = field(default_factory=dict)
    questioned_counts: dict[str, int] = field(default_factory=dict)
    presented_pairs: set[tuple[str, str]] = field(default_factory=set)
    contradictions: list[ContradictionRecord] = field(default_factory=list)
    suspect_evasion_flags: dict[str, int] = field(default_factory=dict)
    suspect_secret_flags: dict[str, bool] = field(default_factory=dict)
    rival_discovered_evidence: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "max_turns": self.max_turns,
            "searched_locations": sorted(self.searched_locations),
            "discovered_evidence": sorted(self.discovered_evidence),
            "examined_evidence": sorted(self.examined_evidence),
            "revealed_claims": {
                sid: [
                    {
                        "id": c.id,
                        "suspect_id": c.suspect_id,
                        "topic": c.topic,
                        "claim_text": c.claim_text,
                        "truthful": c.truthful,
                        "contradicted_by_evidence_id": c.contradicted_by_evidence_id,
                        "reveals_if_pressed": c.reveals_if_pressed,
                        "confront_reaction": c.confront_reaction,
                    }
                    for c in claims
                ]
                for sid, claims in self.revealed_claims.items()
            },
            "questioned_counts": dict(self.questioned_counts),
            "presented_pairs": [list(p) for p in sorted(self.presented_pairs)],
            "contradictions": [
                {
                    "evidence_id": c.evidence_id,
                    "suspect_id": c.suspect_id,
                    "claim_id": c.claim_id,
                    "description": c.description,
                    "severity": c.severity,
                }
                for c in self.contradictions
            ],
            "suspect_evasion_flags": dict(self.suspect_evasion_flags),
            "suspect_secret_flags": dict(self.suspect_secret_flags),
            "rival_discovered_evidence": sorted(self.rival_discovered_evidence),
        }


@dataclass
class DetectiveBeliefState:
    """Belief distribution and reasoning trace maintained by a Detective AI."""

    suspicion: dict[str, float]
    confidence: float
    top_suspect_id: str | None
    reasoning_steps: list[str] = field(default_factory=list)
    last_decision_summary: str = ""
    recommended_action: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class AccusationResult:
    """Terminal outcome of an investigation."""

    accused_suspect_id: str | None
    actual_culprit_id: str
    outcome: str  # "correct", "false_accusation", "inconclusive"
    confidence: float
    reason: str
    actions_taken: int
    decision_time_ms: float = 0.0
