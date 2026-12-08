"""Data-driven case loader and schema validator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from mindheist.config import CASES_DIR
from mindheist.models import (
    CaseBundle,
    CaseTruth,
    Evidence,
    Location,
    PublicCaseInfo,
    StatementClaim,
    SuspectPrivateState,
    SuspectProfile,
)


class CaseValidationError(ValueError):
    """Raised when a case JSON file fails structural or consistency validation."""


def _parse_case_dict(raw: dict) -> CaseBundle:
    case_id = raw["case_id"]
    suspects: list[SuspectProfile] = []
    privates: dict[str, SuspectPrivateState] = {}
    culprit_ids: list[str] = []

    for s in raw["suspects"]:
        sid = s["id"]
        suspects.append(
            SuspectProfile(
                id=sid,
                name=s["name"],
                role=s["role"],
                personality=s["personality"],
                background=s["background"],
                motive=s["motive"],
                relationships=dict(s.get("relationships", {})),
                public_alibi=s["public_alibi"],
            )
        )
        claims = [
            StatementClaim(
                id=c["id"],
                suspect_id=sid,
                topic=c["topic"],
                claim_text=c["claim_text"],
                truthful=bool(c["truthful"]),
                contradicted_by_evidence_id=c.get("contradicted_by_evidence_id"),
                reveals_if_pressed=c.get("reveals_if_pressed", ""),
                confront_reaction=c.get("confront_reaction", ""),
            )
            for c in s.get("claims", [])
        ]
        is_culprit = bool(s.get("is_culprit", False))
        if is_culprit:
            culprit_ids.append(sid)
        privates[sid] = SuspectPrivateState(
            suspect_id=sid,
            is_culprit=is_culprit,
            secret=s["secret"],
            secret_is_crime_related=bool(s.get("secret_is_crime_related", False)),
            knowledge_items=list(s.get("knowledge_items", [])),
            pressure_threshold=int(s.get("pressure_threshold", 2)),
            claims=claims,
        )

    if len(suspects) != 5:
        raise CaseValidationError(f"Case {case_id}: expected 5 suspects, found {len(suspects)}")
    if len(culprit_ids) != 1:
        raise CaseValidationError(f"Case {case_id}: expected exactly 1 culprit, found {len(culprit_ids)}")
    if culprit_ids[0] != raw["culprit_id"]:
        raise CaseValidationError(f"Case {case_id}: culprit_id mismatch")

    locations: list[Location] = []
    evidence_catalog: dict[str, Evidence] = {}
    for ev in raw["evidence"]:
        ev_obj = Evidence(
            id=ev["id"],
            name=ev["name"],
            location_id=ev["location_id"],
            category=ev["category"],
            summary=ev["summary"],
            examination_detail=ev["examination_detail"],
            reliability=float(ev["reliability"]),
            relevance_weight=float(ev["relevance_weight"]),
            implicated_suspect_ids=list(ev.get("implicated_suspect_ids", [])),
            exonerated_suspect_ids=list(ev.get("exonerated_suspect_ids", [])),
            contradicts_claim_ids=list(ev.get("contradicts_claim_ids", [])),
            is_red_herring=bool(ev.get("is_red_herring", False)),
        )
        evidence_catalog[ev_obj.id] = ev_obj

    for loc in raw["locations"]:
        for eid in loc["evidence_ids"]:
            if eid not in evidence_catalog:
                raise CaseValidationError(f"Case {case_id}: unknown evidence {eid} in location {loc['id']}")
        locations.append(
            Location(
                id=loc["id"],
                name=loc["name"],
                description=loc["description"],
                evidence_ids=list(loc["evidence_ids"]),
                ambient_note=loc.get("ambient_note", ""),
            )
        )

    public = PublicCaseInfo(
        case_id=case_id,
        title=raw["title"],
        setting=raw["setting"],
        crime_summary=raw["crime_summary"],
        victim_or_target=raw["victim_or_target"],
        suspects=suspects,
        locations=locations,
        evidence_catalog=evidence_catalog,
    )
    truth = CaseTruth(
        case_id=case_id,
        culprit_id=raw["culprit_id"],
        true_method=raw["true_method"],
        true_timeline=list(raw["true_timeline"]),
        solution_summary=raw["solution_summary"],
        suspect_privates=privates,
    )
    return CaseBundle(public=public, truth=truth)


def load_case_file(path: Path) -> CaseBundle:
    """Load and validate a single case JSON file."""
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return _parse_case_dict(raw)


def load_all_cases(cases_dir: Path | None = None) -> list[CaseBundle]:
    """Load all case JSON files sorted by filename."""
    target_dir = cases_dir or CASES_DIR
    bundles: list[CaseBundle] = []
    for path in sorted(target_dir.glob("*.json")):
        bundles.append(load_case_file(path))
    if not bundles:
        raise CaseValidationError(f"No case files found in {target_dir}")
    return bundles


def list_case_summaries(bundles: Iterable[CaseBundle]) -> list[dict[str, str]]:
    """Return lightweight public summaries for menus."""
    return [
        {
            "case_id": b.public.case_id,
            "title": b.public.title,
            "setting": b.public.setting,
            "crime_summary": b.public.crime_summary,
        }
        for b in bundles
    ]
