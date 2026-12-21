"""Improved Detective AI using Bayesian belief updates, Q-learning policy, and grounded explanations."""

from __future__ import annotations

import math

from mindheist.ai.detective_base import BaseDetectiveAI, PlannedAction
from mindheist.ai.learning import (
    LearningMemory,
    encode_observation_state,
    load_learning_memory,
)
from mindheist.ai.search import InvestigationSearchPlanner
from mindheist.config import Difficulty, QuestionStyle, SearchStrategy, SEARCH_STRATEGY_LABELS
from mindheist.models import DetectiveBeliefState, DetectiveObservation


class ImprovedDetectiveAI(BaseDetectiveAI):
    """Probabilistic & RL-enhanced Detective AI.

    Combines:
    1. Bayesian log-likelihood posterior weighted by evidence reliability & relevance.
    2. Persistent Tabular Q-Learning policy scaled by difficulty level.
    3. Grounded natural-language explanations distinguishing facts, suspicions,
       inferences, uncertainty, and learned experience.
    """

    name = "Improved Bayesian + RL AI"

    def __init__(
        self,
        difficulty: Difficulty = Difficulty.MEDIUM,
        seed: int = 42,
        memory: LearningMemory | None = None,
        explore_eps: float = 0.0,
        search_strategy: SearchStrategy = SearchStrategy.ASTAR,
    ) -> None:
        super().__init__(difficulty=difficulty, seed=seed, search_strategy=search_strategy)
        self.memory: LearningMemory = memory if memory is not None else load_learning_memory()
        self.explore_eps = explore_eps
        self.last_action_key: str | None = None
        self.planner = InvestigationSearchPlanner(max_depth=3, max_nodes=48)
        self.last_diagnostics: dict = {}

    def _q_blend_weight(self) -> float:
        if self.memory.total_episodes == 0 and self.memory.total_player_games == 0:
            return 0.0
        if self.difficulty == Difficulty.EASY:
            return 0.15
        if self.difficulty == Difficulty.MEDIUM:
            return 0.60
        return 1.00

    def evaluate_beliefs(self, obs: DetectiveObservation) -> DetectiveBeliefState:
        suspects = obs.case.suspects
        name_by_id = {s.id: s.name for s in suspects}
        log_beliefs: dict[str, float] = {s.id: 0.0 for s in suspects}
        reasons: list[str] = []

        for eid in sorted(obs.discovered_evidence):
            ev = obs.case.evidence_catalog[eid]
            examined = eid in obs.examined_evidence

            rel_factor = (
                (1.0 - self.profile.reliability_weighting) * 0.65
                + self.profile.reliability_weighting * (ev.reliability * ev.relevance_weight)
            )
            if examined and (ev.is_red_herring or ev.relevance_weight < 0.35):
                rel_factor *= 0.15
                reasons.append(
                    f"[Inference] Examined '{ev.name}' and discounted it as low-relevance/unrelated to the core crime."
                )
            elif examined:
                rel_factor *= 1.35

            for sid in ev.implicated_suspect_ids:
                log_beliefs[sid] += 1.45 * rel_factor
            for sid in ev.exonerated_suspect_ids:
                exon_weight = 1.60 * ev.reliability if examined else 0.70 * ev.reliability
                log_beliefs[sid] -= exon_weight
                if examined:
                    reasons.append(
                        f"[Fact] '{ev.name}' (reliability {ev.reliability:.0%}) supports {name_by_id.get(sid, sid)}'s alibi."
                    )

            if examined and ev.implicated_suspect_ids and not ev.is_red_herring:
                targets = ", ".join(name_by_id.get(sid, sid) for sid in ev.implicated_suspect_ids)
                reasons.append(
                    f"[Fact] Verified {ev.category} evidence '{ev.name}' (rel {ev.reliability:.0%}) implicates {targets}."
                )

        contradiction_counts: dict[str, int] = {s.id: 0 for s in suspects}
        for c in obs.contradictions:
            ev = obs.case.evidence_catalog.get(c.evidence_id)
            is_rh = ev.is_red_herring if ev else False
            weight = 0.25 if is_rh else (1.85 * self.profile.contradiction_weight * c.severity)
            log_beliefs[c.suspect_id] += weight
            if not is_rh:
                contradiction_counts[c.suspect_id] += 1
                s_name = name_by_id.get(c.suspect_id, c.suspect_id)
                ev_name = ev.name if ev else c.evidence_id
                reasons.append(
                    f"[Contradiction] {s_name}'s statement conflicts directly with '{ev_name}'."
                )

        for sid, ev_count in obs.suspect_evasion_flags.items():
            if ev_count > 0:
                log_beliefs[sid] += min(0.45, 0.15 * ev_count)
                reasons.append(
                    f"[Suspicion] {name_by_id.get(sid, sid)} gave {ev_count} evasive response(s) (treated as behavioral cue, not proof)."
                )

        if self.profile.observation_noise > 0:
            for sid in log_beliefs:
                log_beliefs[sid] += self.rng.uniform(
                    -self.profile.observation_noise * 0.5,
                    self.profile.observation_noise * 0.5,
                )

        max_lb = max(log_beliefs.values()) if log_beliefs else 0.0
        exp_b = {sid: math.exp(max(-10.0, min(10.0, v - max_lb))) for sid, v in log_beliefs.items()}
        total = sum(exp_b.values()) or 1.0
        posterior = {sid: round(val / total, 4) for sid, val in exp_b.items()}

        sorted_s = sorted(posterior.items(), key=lambda kv: kv[1], reverse=True)
        top_id = sorted_s[0][0] if sorted_s else None
        top_prob = sorted_s[0][1] if sorted_s else 0.0
        runner_prob = sorted_s[1][1] if len(sorted_s) > 1 else 0.0

        entropy = -sum(p * math.log2(max(p, 1e-9)) for p in posterior.values())
        top_name = name_by_id.get(top_id, "None") if top_id else "None"
        gap_note = (
            "Uncertainty remains high between leading suspects."
            if (top_prob - runner_prob) < 0.20
            else f"{top_name} leads clearly by {(top_prob - runner_prob):.0%}."
        )
        exp_note = (
            f" | Learned policy: {self.memory.total_episodes} episodes ({self.memory.overall_accuracy():.0%} acc)."
            if self.memory.total_episodes > 0
            else ""
        )
        summary = (
            f"[Inference] Leading suspect: {top_name} ({top_prob:.0%}), entropy {entropy:.2f} bits, "
            f"{sum(contradiction_counts.values())} verified contradiction(s). {gap_note}{exp_note}"
        )
        return DetectiveBeliefState(
            suspicion=posterior,
            confidence=top_prob,
            top_suspect_id=top_id,
            reasoning_steps=reasons[-6:] if reasons else ["[Uncertainty] No verified physical or digital leads yet."],
            last_decision_summary=summary,
            diagnostics=dict(self.last_diagnostics),
        )

    def choose_action(self, obs: DetectiveObservation) -> PlannedAction:
        beliefs = self.evaluate_beliefs(obs)
        state_key = encode_observation_state(obs, beliefs)
        name_by_id = {s.id: s.name for s in obs.case.suspects}
        top_id = beliefs.top_suspect_id
        top_name = name_by_id.get(top_id, "the lead suspect") if top_id else "the lead suspect"
        examined_count = len(obs.examined_evidence)
        core_contradictions = [
            c for c in obs.contradictions if not obs.case.evidence_catalog[c.evidence_id].is_red_herring
        ]

        # Build legal high-level action candidates
        candidates: dict[str, PlannedAction] = {}
        unexamined = [
            obs.case.evidence_catalog[eid]
            for eid in obs.discovered_evidence
            if eid not in obs.examined_evidence
        ]
        if unexamined and self.rng.random() >= self.profile.overlook_evidence_prob:
            best_ev = max(unexamined, key=lambda e: e.reliability * e.relevance_weight)
            candidates["examine_best"] = PlannedAction(
                "examine_evidence",
                target_id=best_ev.id,
                rationale=(
                    f"Examining '{best_ev.name}' ({best_ev.category}) because unexamined clues may confirm "
                    f"reliability ({best_ev.reliability:.0%}) and separate facts from red herrings."
                ),
            )

        ranked_suspects = sorted(obs.case.suspects, key=lambda s: beliefs.suspicion.get(s.id, 0.0), reverse=True)
        for s in ranked_suspects[:2]:
            for eid in sorted(obs.examined_evidence):
                ev = obs.case.evidence_catalog[eid]
                if (s.id, eid) in obs.presented_pairs or ev.is_red_herring:
                    continue
                if s.id in ev.implicated_suspect_ids or ev.contradicts_claim_ids:
                    candidates["present_contradict"] = PlannedAction(
                        "present_evidence",
                        target_id=s.id,
                        secondary_id=eid,
                        rationale=(
                            f"Presenting verified evidence '{ev.name}' to {s.name} to test their alibi "
                            f"and expose potential timeline contradictions."
                        ),
                    )
                    break
            if "present_contradict" in candidates:
                break

        unsearched = [loc for loc in obs.case.locations if loc.id not in obs.searched_locations]
        if unsearched:
            def loc_score(loc) -> float:
                unseen = sum(1 for eid in loc.evidence_ids if eid not in obs.discovered_evidence)
                return unseen + (0.3 if any(k in loc.id for k in ("control", "ctrl", "server", "annex")) else 0.0)

            best_loc = max(unsearched, key=loc_score)
            candidates["search_high_info"] = PlannedAction(
                "search_location",
                target_id=best_loc.id,
                rationale=(
                    f"Investigating {best_loc.name} because it remains unsearched and is expected to yield "
                    f"high-information physical or digital logs."
                ),
            )

        target_s = ranked_suspects[0]
        if obs.questioned_counts.get(target_s.id, 0) >= 2 and len(ranked_suspects) > 1:
            target_s = ranked_suspects[1]

        # Adapt interrogation style if player/suspects frequently evade
        evasive_bias = self.memory.player_adaptation.get("evasive_responses", 0) > 3
        candidates["interrogate_press"] = PlannedAction(
            "interrogate",
            target_id=target_s.id,
            secondary_id=QuestionStyle.PRESS.value,
            rationale=(
                f"Pressing {target_s.name}'s alibi ({target_s.public_alibi}) to uncover verifiable claims "
                f"and resolve remaining uncertainty ({beliefs.confidence:.0%} confidence)."
            ),
        )
        candidates["interrogate_confront"] = PlannedAction(
            "interrogate",
            target_id=target_s.id,
            secondary_id=QuestionStyle.CONFRONT.value,
            rationale=(
                f"Confronting {target_s.name} firmly based on {len(core_contradictions)} contradiction(s)"
                + (" and prior evasive patterns." if evasive_bias else ".")
            ),
        )
        coop_target = ranked_suspects[-1] if len(ranked_suspects) > 1 else target_s
        candidates["interrogate_friendly"] = PlannedAction(
            "interrogate",
            target_id=coop_target.id,
            secondary_id=QuestionStyle.FRIENDLY.value,
            rationale=f"Using friendly inquiry with {coop_target.name} to gather witness observations.",
        )

        # Accusation eligibility with premature-accusation guard
        ready_to_accuse = (
            top_id is not None
            and beliefs.confidence >= self.profile.accuse_threshold
            and examined_count >= self.profile.min_examined_before_accuse
            and (len(core_contradictions) >= 1 or beliefs.confidence >= 0.82)
        )
        if ready_to_accuse:
            candidates["accuse_top"] = PlannedAction(
                "accuse",
                target_id=top_id,
                rationale=(
                    f"[Confirmed Inference] Accusing {top_name} ({beliefs.confidence:.0%} posterior) "
                    f"supported by {examined_count} examined clues and {len(core_contradictions)} contradiction(s)."
                ),
            )

        if obs.turn >= obs.max_turns:
            if self.profile.allow_inconclusive and (
                top_id is None or beliefs.confidence < max(0.45, self.profile.accuse_threshold - 0.15)
            ):
                self.last_action_key = "accuse_top"
                return PlannedAction(
                    "inconclusive",
                    rationale=(
                        f"[Uncertainty] Postponing accusation at final turn because {beliefs.confidence:.0%} "
                        f"confidence does not sufficiently rule out competing suspects."
                    ),
                )
            self.last_action_key = "accuse_top"
            return PlannedAction(
                "accuse",
                target_id=top_id,
                rationale=f"Final-turn decision selecting {top_name} ({beliefs.confidence:.0%} posterior).",
            )

        # Epsilon-greedy exploration during self-play training
        search_res = self.planner.plan(obs, beliefs, self.search_strategy)
        self.last_diagnostics = {
            "model": self.name,
            "search": SEARCH_STRATEGY_LABELS.get(self.search_strategy, self.search_strategy.value),
            "nodes_expanded": search_res.nodes_expanded,
            "frontier_size": search_res.frontier_size,
            "path_preview": search_res.path_preview,
            "cost_g": search_res.cost_g,
            "heuristic_h": search_res.heuristic_h,
            "total_f": search_res.total_f,
        }

        legal_keys = list(candidates.keys())
        if self.explore_eps > 0 and self.rng.random() < self.explore_eps:
            chosen_key = self.rng.choice(legal_keys)
            self.last_action_key = chosen_key
            return candidates[chosen_key]

        # Heuristic priority order (or search-guided action when not accusing)
        heuristic_order = [
            "accuse_top",
            "examine_best",
            "present_contradict",
            "search_high_info",
            "interrogate_confront" if (core_contradictions or evasive_bias) else "interrogate_press",
            "interrogate_press",
            "interrogate_friendly",
        ]
        heuristic_key = next((k for k in heuristic_order if k in candidates), legal_keys[0])
        if "accuse_top" not in candidates and search_res.best_action is not None:
            for k, cand in candidates.items():
                if (cand.action_type, cand.target_id) == (search_res.best_action.action_type, search_res.best_action.target_id):
                    heuristic_key = k
                    break

        # Blend with learned Q-values according to difficulty
        blend = self._q_blend_weight()
        if blend > 0.0 and legal_keys:
            best_q_key, best_q_val = self.memory.best_action(state_key, legal_keys)
            if best_q_val > 0.2 and (blend >= 0.6 or self.rng.random() < blend):
                chosen = candidates[best_q_key]
                self.last_action_key = best_q_key
                st = self.memory.strategy_stats.get(best_q_key, {})
                uses = st.get("uses", 0)
                succ = st.get("successes", 0)
                win_pct = f"{(succ / uses):.0%}" if uses > 0 else "N/A"
                learned_note = (
                    f" [Learned Policy: {self.memory.total_episodes} episodes, "
                    f"'{best_q_key}' Q={best_q_val:.2f}, {win_pct} success]"
                )
                return PlannedAction(
                    chosen.action_type,
                    target_id=chosen.target_id,
                    secondary_id=chosen.secondary_id,
                    rationale=chosen.rationale + learned_note,
                )

        self.last_action_key = heuristic_key
        return candidates[heuristic_key]
