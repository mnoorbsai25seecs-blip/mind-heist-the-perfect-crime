"""Baseline Detective AI using simple additive scoring and greedy sequential actions."""

from __future__ import annotations

from mindheist.ai.detective_base import BaseDetectiveAI, PlannedAction
from mindheist.config import QuestionStyle
from mindheist.models import DetectiveBeliefState, DetectiveObservation


class BaselineDetectiveAI(BaseDetectiveAI):
    """Benchmark rule-based detective agent.

    Characteristics:
    - Equal-weight additive suspect scoring (ignores evidence reliability & red herrings).
    - Greedy sequential location & evidence order (no information-gain lookahead).
    - Simple threshold accusation without multi-source corroboration checks.
    """

    name = "Baseline Rule-Based AI"

    def evaluate_beliefs(self, obs: DetectiveObservation) -> DetectiveBeliefState:
        scores: dict[str, float] = {s.id: 1.0 for s in obs.case.suspects}
        reasons: list[str] = []

        for eid in sorted(obs.discovered_evidence):
            ev = obs.case.evidence_catalog[eid]
            for sid in ev.implicated_suspect_ids:
                scores[sid] += 1.0
            for sid in ev.exonerated_suspect_ids:
                scores[sid] -= 0.4
            if ev.implicated_suspect_ids:
                reasons.append(f"Baseline link: {ev.name} -> {', '.join(ev.implicated_suspect_ids)}")

        for c in obs.contradictions:
            scores[c.suspect_id] += 0.9 * self.profile.contradiction_weight
            reasons.append(f"Contradiction noted for {c.suspect_id} ({c.evidence_id})")

        for sid, ev_count in obs.suspect_evasion_flags.items():
            if ev_count > 0:
                scores[sid] += 0.35 * ev_count

        if self.profile.observation_noise > 0:
            for sid in scores:
                scores[sid] += self.rng.uniform(-self.profile.observation_noise, self.profile.observation_noise)

        probs = self._normalize_scores(scores)
        top_id = max(probs, key=probs.get) if probs else None
        top_prob = probs[top_id] if top_id else 0.0

        return DetectiveBeliefState(
            suspicion=probs,
            confidence=top_prob,
            top_suspect_id=top_id,
            reasoning_steps=reasons[-6:] if reasons else ["Collecting initial leads."],
            last_decision_summary=(
                f"Baseline additive score favors {top_id} ({top_prob:.0%})." if top_id else "No suspects scored."
            ),
        )

    def choose_action(self, obs: DetectiveObservation) -> PlannedAction:
        beliefs = self.evaluate_beliefs(obs)
        top_id = beliefs.top_suspect_id

        # Accuse if threshold reached or out of turns
        if top_id and (
            (beliefs.confidence >= self.profile.accuse_threshold and len(obs.discovered_evidence) >= 3)
            or obs.turn >= obs.max_turns
        ):
            if obs.turn >= obs.max_turns and self.profile.allow_inconclusive and beliefs.confidence < 0.35:
                return PlannedAction("inconclusive", rationale="Baseline AI ran out of turns with low confidence.")
            return PlannedAction(
                "accuse",
                target_id=top_id,
                rationale=f"Baseline score ({beliefs.confidence:.0%}) crossed threshold.",
            )

        # 1. Search next unsearched location in order (may overlook at Easy difficulty)
        unsearched = [loc for loc in obs.case.locations if loc.id not in obs.searched_locations]
        if unsearched:
            idx = 0
            if len(unsearched) > 1 and self.rng.random() < self.profile.overlook_evidence_prob:
                idx = self.rng.randrange(len(unsearched))
            loc = unsearched[idx]
            return PlannedAction("search_location", target_id=loc.id, rationale=f"Sequential search of {loc.name}.")

        # 2. Examine next unexamined evidence
        unexamined = [eid for eid in sorted(obs.discovered_evidence) if eid not in obs.examined_evidence]
        if unexamined and self.rng.random() >= self.profile.overlook_evidence_prob:
            eid = unexamined[0]
            return PlannedAction("examine_evidence", target_id=eid, rationale=f"Examining {eid}.")

        # 3. Present evidence if we have any unpresented pair with top suspect
        if top_id:
            for eid in sorted(obs.discovered_evidence):
                if (top_id, eid) not in obs.presented_pairs:
                    return PlannedAction(
                        "present_evidence",
                        target_id=top_id,
                        secondary_id=eid,
                        rationale=f"Presenting {eid} to {top_id}.",
                    )

        # 4. Question least-questioned suspect
        least_s = min(obs.case.suspects, key=lambda s: obs.questioned_counts.get(s.id, 0))
        return PlannedAction(
            "interrogate",
            target_id=least_s.id,
            secondary_id=QuestionStyle.PRESS.value,
            rationale=f"Baseline interrogation of {least_s.name}.",
        )
