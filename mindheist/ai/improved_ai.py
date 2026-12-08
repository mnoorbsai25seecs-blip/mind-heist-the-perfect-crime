"""Improved Detective AI using Bayesian belief updates, reliability weighting, and info-gain search."""

from __future__ import annotations

import math

from mindheist.ai.detective_base import BaseDetectiveAI, PlannedAction
from mindheist.config import QuestionStyle
from mindheist.models import DetectiveBeliefState, DetectiveObservation


class ImprovedDetectiveAI(BaseDetectiveAI):
    """Probabilistic & strategic Detective AI.

    Key AI concepts:
    1. Bayesian log-likelihood posterior over suspects weighted by evidence reliability & relevance.
    2. Explicit distinction between examined forensic proof and red herrings / unrelated secrets.
    3. Contradiction detection & corroboration requirements to prevent premature accusations.
    4. Expected Information Gain (entropy reduction) for choosing locations, examinations,
       evidence presentations, and adaptive interrogation styles.
    """

    name = "Improved Bayesian Info-Gain AI"

    def evaluate_beliefs(self, obs: DetectiveObservation) -> DetectiveBeliefState:
        suspects = obs.case.suspects
        # Uniform prior log-odds
        log_beliefs: dict[str, float] = {s.id: 0.0 for s in suspects}
        reasons: list[str] = []

        for eid in sorted(obs.discovered_evidence):
            ev = obs.case.evidence_catalog[eid]
            examined = eid in obs.examined_evidence

            # Base reliability & relevance weighting scaled by difficulty profile
            rel_factor = (
                (1.0 - self.profile.reliability_weighting) * 0.65
                + self.profile.reliability_weighting * (ev.reliability * ev.relevance_weight)
            )
            # If examined and identified as low-relevance / red herring, heavily discount it
            if examined and (ev.is_red_herring or ev.relevance_weight < 0.35):
                rel_factor *= 0.15
                reasons.append(f"Discounted low-relevance lead: {ev.name}")
            elif examined:
                rel_factor *= 1.35

            for sid in ev.implicated_suspect_ids:
                log_beliefs[sid] += 1.45 * rel_factor
            for sid in ev.exonerated_suspect_ids:
                exon_weight = 1.60 * ev.reliability if examined else 0.70 * ev.reliability
                log_beliefs[sid] -= exon_weight

            if examined and ev.implicated_suspect_ids and not ev.is_red_herring:
                reasons.append(
                    f"Verified {ev.category} evidence '{ev.name}' (rel {ev.reliability:.2f}) -> {', '.join(ev.implicated_suspect_ids)}"
                )

        # Contradictions carry strong Bayesian likelihood shift
        contradiction_counts: dict[str, int] = {s.id: 0 for s in suspects}
        for c in obs.contradictions:
            ev = obs.case.evidence_catalog.get(c.evidence_id)
            is_rh = ev.is_red_herring if ev else False
            weight = 0.25 if is_rh else (1.85 * self.profile.contradiction_weight * c.severity)
            log_beliefs[c.suspect_id] += weight
            if not is_rh:
                contradiction_counts[c.suspect_id] += 1
                reasons.append(f"Key contradiction: {c.suspect_id} refuted by {c.evidence_id}")

        # Evasion only nudges suspicion modestly (suspicious != guilty)
        for sid, ev_count in obs.suspect_evasion_flags.items():
            if ev_count > 0:
                log_beliefs[sid] += min(0.45, 0.15 * ev_count)

        # Small noise scaled by difficulty
        if self.profile.observation_noise > 0:
            for sid in log_beliefs:
                log_beliefs[sid] += self.rng.uniform(
                    -self.profile.observation_noise * 0.5,
                    self.profile.observation_noise * 0.5,
                )

        # Softmax posterior normalization
        max_lb = max(log_beliefs.values()) if log_beliefs else 0.0
        exp_b = {sid: math.exp(max(-10.0, min(10.0, v - max_lb))) for sid, v in log_beliefs.items()}
        total = sum(exp_b.values()) or 1.0
        posterior = {sid: round(val / total, 4) for sid, val in exp_b.items()}

        top_id = max(posterior, key=posterior.get) if posterior else None
        top_prob = posterior[top_id] if top_id else 0.0

        # Entropy for info-gain awareness
        entropy = -sum(p * math.log2(max(p, 1e-9)) for p in posterior.values())
        summary = (
            f"Posterior favors {top_id} ({top_prob:.0%}), H={entropy:.2f} bits, "
            f"{sum(contradiction_counts.values())} core contradiction(s)."
            if top_id
            else "Awaiting evidence."
        )
        return DetectiveBeliefState(
            suspicion=posterior,
            confidence=top_prob,
            top_suspect_id=top_id,
            reasoning_steps=reasons[-6:] if reasons else ["Gathering initial physical and digital leads."],
            last_decision_summary=summary,
        )

    def choose_action(self, obs: DetectiveObservation) -> PlannedAction:
        beliefs = self.evaluate_beliefs(obs)
        top_id = beliefs.top_suspect_id
        examined_count = len(obs.examined_evidence)
        core_contradictions = [
            c for c in obs.contradictions
            if not obs.case.evidence_catalog[c.evidence_id].is_red_herring
        ]

        # Premature-accusation guard: require confidence + examined proof + contradiction (unless final turn)
        ready_to_accuse = (
            top_id is not None
            and beliefs.confidence >= self.profile.accuse_threshold
            and examined_count >= self.profile.min_examined_before_accuse
            and (len(core_contradictions) >= 1 or beliefs.confidence >= 0.82)
        )
        if ready_to_accuse:
            return PlannedAction(
                "accuse",
                target_id=top_id,
                rationale=f"High posterior ({beliefs.confidence:.0%}) corroborated by {examined_count} examined clues.",
            )

        if obs.turn >= obs.max_turns:
            if self.profile.allow_inconclusive and (
                top_id is None or beliefs.confidence < max(0.45, self.profile.accuse_threshold - 0.15)
            ):
                return PlannedAction(
                    "inconclusive",
                    rationale=f"Insufficient corroborated proof ({beliefs.confidence:.0%}); avoiding false accusation.",
                )
            return PlannedAction(
                "accuse",
                target_id=top_id,
                rationale=f"Final-turn decision on highest posterior ({beliefs.confidence:.0%}).",
            )

        # Priority 1: Examine highest-information unexamined evidence first
        unexamined = [
            obs.case.evidence_catalog[eid]
            for eid in obs.discovered_evidence
            if eid not in obs.examined_evidence
        ]
        if unexamined and self.rng.random() >= self.profile.overlook_evidence_prob:
            best_ev = max(unexamined, key=lambda e: e.reliability * e.relevance_weight)
            return PlannedAction(
                "examine_evidence",
                target_id=best_ev.id,
                rationale=f"Examining high-value {best_ev.category} clue: {best_ev.name}.",
            )

        # Priority 2: Present contradicting or implicating examined evidence to top suspects
        ranked_suspects = sorted(obs.case.suspects, key=lambda s: beliefs.suspicion.get(s.id, 0.0), reverse=True)
        for s in ranked_suspects[:2]:
            for eid in sorted(obs.examined_evidence):
                ev = obs.case.evidence_catalog[eid]
                if (s.id, eid) in obs.presented_pairs or ev.is_red_herring:
                    continue
                if s.id in ev.implicated_suspect_ids or ev.contradicts_claim_ids:
                    return PlannedAction(
                        "present_evidence",
                        target_id=s.id,
                        secondary_id=eid,
                        rationale=f"Confronting {s.name} with verified evidence ({ev.name}).",
                    )

        # Priority 3: Search unsearched location with highest expected info gain
        unsearched = [loc for loc in obs.case.locations if loc.id not in obs.searched_locations]
        if unsearched:
            # Prefer locations not yet overlapped by rival discoveries, or with technical/forensic cues
            def loc_score(loc) -> float:
                unseen = sum(1 for eid in loc.evidence_ids if eid not in obs.discovered_evidence)
                return unseen + (0.3 if "control" in loc.id or "server" in loc.id or "annex" in loc.id else 0.0)

            best_loc = max(unsearched, key=loc_score)
            return PlannedAction(
                "search_location",
                target_id=best_loc.id,
                rationale=f"Targeting {best_loc.name} for maximum expected information gain.",
            )

        # Priority 4: Adaptive interrogation of top uncertain suspect
        target_s = ranked_suspects[0]
        q_count = obs.questioned_counts.get(target_s.id, 0)
        if q_count >= 2:
            # Shift to second suspect to cross-check alibis
            target_s = ranked_suspects[1] if len(ranked_suspects) > 1 else target_s
        style = QuestionStyle.CONFRONT if obs.contradictions else QuestionStyle.PRESS
        return PlannedAction(
            "interrogate",
            target_id=target_s.id,
            secondary_id=style.value,
            rationale=f"Adaptive {style.value} interrogation of {target_s.name} to resolve uncertainty.",
        )
