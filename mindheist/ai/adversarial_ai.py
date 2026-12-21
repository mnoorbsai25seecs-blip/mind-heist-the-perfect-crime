"""CS-272 Adversarial and Stochastic Game-Tree Detective AI Models.

Implements:
- MinimaxDetectiveAI (depth-limited Minimax with Alpha-Beta Pruning)
- ExpectimaxDetectiveAI (MAX + CHANCE expected-utility tree)
- ExpectiminimaxDetectiveAI (3-ply MAX -> CHANCE -> MIN game tree)

All agents strictly operate on `DetectiveObservation` (zero access to `CaseTruth`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from mindheist.ai.detective_base import BaseDetectiveAI, PlannedAction
from mindheist.ai.search import InvestigationSearchPlanner, SearchResult
from mindheist.config import Difficulty, QuestionStyle, SearchStrategy, SEARCH_STRATEGY_LABELS
from mindheist.models import DetectiveBeliefState, DetectiveObservation


@dataclass(frozen=True)
class _TreeState:
    """Compact observable state node for Minimax / Expectimax / Expectiminimax."""

    top_confidence: float
    entropy: float
    examined_count: int
    contradictions: int
    unsearched_locs: int
    unexamined_evs: int
    evasion_penalty: float

    def utility(self) -> float:
        return round(
            self.top_confidence * 100.0
            - self.entropy * 16.0
            + self.contradictions * 24.0
            + self.examined_count * 7.5
            - self.evasion_penalty * 5.0
            - self.unexamined_evs * 2.0,
            3,
        )


def _compute_bayesian_beliefs(
    ai: BaseDetectiveAI,
    obs: DetectiveObservation,
    model_tag: str,
) -> DetectiveBeliefState:
    """Shared strict-public-info Bayesian belief computation."""
    suspects = obs.case.suspects
    name_by_id = {s.id: s.name for s in suspects}
    log_beliefs: dict[str, float] = {s.id: 0.0 for s in suspects}
    reasons: list[str] = []

    for eid in sorted(obs.discovered_evidence):
        ev = obs.case.evidence_catalog[eid]
        examined = eid in obs.examined_evidence
        rel_factor = (
            (1.0 - ai.profile.reliability_weighting) * 0.65
            + ai.profile.reliability_weighting * (ev.reliability * ev.relevance_weight)
        )
        if examined and (ev.is_red_herring or ev.relevance_weight < 0.35):
            rel_factor *= 0.15
            reasons.append(f"[Inference] Discounted '{ev.name}' as low-relevance/red herring.")
        elif examined:
            rel_factor *= 1.35

        for sid in ev.implicated_suspect_ids:
            log_beliefs[sid] += 1.45 * rel_factor
        for sid in ev.exonerated_suspect_ids:
            exon_weight = 1.60 * ev.reliability if examined else 0.70 * ev.reliability
            log_beliefs[sid] -= exon_weight
        if examined and ev.implicated_suspect_ids and not ev.is_red_herring:
            targets = ", ".join(name_by_id.get(sid, sid) for sid in ev.implicated_suspect_ids)
            reasons.append(f"[Fact] '{ev.name}' ({ev.reliability:.0%}) implicates {targets}.")

    core_contra = 0
    for c in obs.contradictions:
        ev = obs.case.evidence_catalog.get(c.evidence_id)
        is_rh = ev.is_red_herring if ev else False
        weight = 0.25 if is_rh else (1.85 * ai.profile.contradiction_weight * c.severity)
        log_beliefs[c.suspect_id] += weight
        if not is_rh:
            core_contra += 1
            reasons.append(f"[Contradiction] {name_by_id.get(c.suspect_id, c.suspect_id)} conflicts with {ev.name if ev else c.evidence_id}.")

    for sid, ev_count in obs.suspect_evasion_flags.items():
        if ev_count > 0:
            log_beliefs[sid] += min(0.45, 0.15 * ev_count)

    if ai.profile.observation_noise > 0:
        for sid in log_beliefs:
            log_beliefs[sid] += ai.rng.uniform(
                -ai.profile.observation_noise * 0.4,
                ai.profile.observation_noise * 0.4,
            )

    max_lb = max(log_beliefs.values()) if log_beliefs else 0.0
    exp_b = {sid: math.exp(max(-10.0, min(10.0, v - max_lb))) for sid, v in log_beliefs.items()}
    total = sum(exp_b.values()) or 1.0
    posterior = {sid: round(val / total, 4) for sid, val in exp_b.items()}

    sorted_s = sorted(posterior.items(), key=lambda kv: kv[1], reverse=True)
    top_id = sorted_s[0][0] if sorted_s else None
    top_prob = sorted_s[0][1] if sorted_s else 0.0
    entropy = -sum(p * math.log2(max(p, 1e-9)) for p in posterior.values())
    top_name = name_by_id.get(top_id, "None") if top_id else "None"

    return DetectiveBeliefState(
        suspicion=posterior,
        confidence=top_prob,
        top_suspect_id=top_id,
        reasoning_steps=reasons[-6:] if reasons else ["[Uncertainty] Gathering initial leads."],
        last_decision_summary=(
            f"[{model_tag}] Lead: {top_name} ({top_prob:.0%}), entropy {entropy:.2f} bits, "
            f"{core_contra} contradiction(s)."
        ),
    )


class _GameTreeDetectiveBase(BaseDetectiveAI):
    """Shared candidate generation and search-planner integration for game-tree AI models."""

    def __init__(
        self,
        difficulty: Difficulty = Difficulty.MEDIUM,
        seed: int = 42,
        search_strategy: SearchStrategy = SearchStrategy.ASTAR,
    ) -> None:
        super().__init__(difficulty=difficulty, seed=seed, search_strategy=search_strategy)
        self.planner = InvestigationSearchPlanner(max_depth=3, max_nodes=48)
        self.last_diagnostics: dict[str, Any] = {}

    def _base_tree_state(self, obs: DetectiveObservation, beliefs: DetectiveBeliefState) -> _TreeState:
        entropy = -sum(p * math.log2(max(p, 1e-9)) for p in beliefs.suspicion.values()) if beliefs.suspicion else 2.3
        core_contra = sum(
            1 for c in obs.contradictions if not obs.case.evidence_catalog[c.evidence_id].is_red_herring
        )
        return _TreeState(
            top_confidence=beliefs.confidence,
            entropy=entropy,
            examined_count=len(obs.examined_evidence),
            contradictions=core_contra,
            unsearched_locs=len([l for l in obs.case.locations if l.id not in obs.searched_locations]),
            unexamined_evs=len([e for e in obs.discovered_evidence if e not in obs.examined_evidence]),
            evasion_penalty=sum(obs.suspect_evasion_flags.values()) * 0.25,
        )

    def _build_candidates(
        self,
        obs: DetectiveObservation,
        beliefs: DetectiveBeliefState,
        search_res: SearchResult,
    ) -> list[tuple[str, PlannedAction]]:
        """Generate legal candidate actions, prioritizing the search planner's recommended first step."""
        cands: list[tuple[str, PlannedAction]] = []
        seen_keys: set[tuple[str, str | None, str | None]] = set()

        def add_cand(tag: str, act: PlannedAction) -> None:
            k = (act.action_type, act.target_id, act.secondary_id)
            if k not in seen_keys:
                seen_keys.add(k)
                cands.append((tag, act))

        if search_res.best_action is not None:
            add_cand("search_plan", search_res.best_action)

        unexamined = [
            obs.case.evidence_catalog[eid]
            for eid in sorted(obs.discovered_evidence)
            if eid not in obs.examined_evidence
        ]
        if unexamined and self.rng.random() >= self.profile.overlook_evidence_prob:
            best_ev = max(unexamined, key=lambda e: e.reliability * e.relevance_weight)
            add_cand(
                "examine",
                PlannedAction(
                    "examine_evidence",
                    target_id=best_ev.id,
                    rationale=f"Examine '{best_ev.name}' (rel {best_ev.reliability:.0%}) to reduce entropy.",
                ),
            )

        ranked_suspects = sorted(obs.case.suspects, key=lambda s: beliefs.suspicion.get(s.id, 0.0), reverse=True)
        for s in ranked_suspects[:2]:
            for eid in sorted(obs.examined_evidence):
                ev = obs.case.evidence_catalog[eid]
                if (s.id, eid) in obs.presented_pairs or ev.is_red_herring:
                    continue
                if s.id in ev.implicated_suspect_ids or ev.contradicts_claim_ids:
                    add_cand(
                        "present",
                        PlannedAction(
                            "present_evidence",
                            target_id=s.id,
                            secondary_id=eid,
                            rationale=f"Present '{ev.name}' to {s.name} to expose timeline contradiction.",
                        ),
                    )
                    break

        unsearched = [loc for loc in obs.case.locations if loc.id not in obs.searched_locations]
        if unsearched:
            best_loc = max(
                unsearched,
                key=lambda l: sum(1 for eid in l.evidence_ids if eid not in obs.discovered_evidence),
            )
            add_cand(
                "search",
                PlannedAction(
                    "search_location",
                    target_id=best_loc.id,
                    rationale=f"Search {best_loc.name} for undiscovered clues.",
                ),
            )

        target_s = ranked_suspects[0]
        if obs.questioned_counts.get(target_s.id, 0) >= 2 and len(ranked_suspects) > 1:
            target_s = ranked_suspects[1]
        core_contra = sum(1 for c in obs.contradictions if not obs.case.evidence_catalog[c.evidence_id].is_red_herring)
        style = QuestionStyle.CONFRONT if core_contra > 0 else QuestionStyle.PRESS
        add_cand(
            "interrogate",
            PlannedAction(
                "interrogate",
                target_id=target_s.id,
                secondary_id=style.value,
                rationale=f"Interrogate {target_s.name} ({style.value}) to test alibi.",
            ),
        )
        return cands

    @staticmethod
    def _apply_max_step(state: _TreeState, tag: str, obs: DetectiveObservation, act: PlannedAction) -> _TreeState:
        if act.action_type == "examine_evidence" and act.target_id:
            ev = obs.case.evidence_catalog[act.target_id]
            gain = 0.04 if ev.is_red_herring else 0.14 * ev.reliability
            return _TreeState(
                top_confidence=min(0.98, state.top_confidence + gain),
                entropy=max(0.05, state.entropy - gain * 1.8),
                examined_count=state.examined_count + 1,
                contradictions=state.contradictions + (1 if ev.contradicts_claim_ids and not ev.is_red_herring else 0),
                unsearched_locs=state.unsearched_locs,
                unexamined_evs=max(0, state.unexamined_evs - 1),
                evasion_penalty=state.evasion_penalty,
            )
        if act.action_type == "present_evidence":
            return _TreeState(
                top_confidence=min(0.98, state.top_confidence + 0.18),
                entropy=max(0.05, state.entropy - 0.35),
                examined_count=state.examined_count,
                contradictions=state.contradictions + 1,
                unsearched_locs=state.unsearched_locs,
                unexamined_evs=state.unexamined_evs,
                evasion_penalty=state.evasion_penalty,
            )
        if act.action_type == "search_location":
            return _TreeState(
                top_confidence=min(0.95, state.top_confidence + 0.06),
                entropy=max(0.1, state.entropy - 0.12),
                examined_count=state.examined_count,
                contradictions=state.contradictions,
                unsearched_locs=max(0, state.unsearched_locs - 1),
                unexamined_evs=state.unexamined_evs + 2,
                evasion_penalty=state.evasion_penalty,
            )
        # interrogate
        return _TreeState(
            top_confidence=min(0.95, state.top_confidence + 0.07),
            entropy=max(0.1, state.entropy - 0.14),
            examined_count=state.examined_count,
            contradictions=state.contradictions,
            unsearched_locs=state.unsearched_locs,
            unexamined_evs=state.unexamined_evs,
            evasion_penalty=state.evasion_penalty,
        )

    def _ready_to_accuse(self, obs: DetectiveObservation, beliefs: DetectiveBeliefState) -> PlannedAction | None:
        top_id = beliefs.top_suspect_id
        core_contra = [c for c in obs.contradictions if not obs.case.evidence_catalog[c.evidence_id].is_red_herring]
        if (
            top_id is not None
            and beliefs.confidence >= self.profile.accuse_threshold
            and len(obs.examined_evidence) >= self.profile.min_examined_before_accuse
            and (len(core_contra) >= 1 or beliefs.confidence >= 0.82)
        ):
            name = next((s.name for s in obs.case.suspects if s.id == top_id), top_id)
            return PlannedAction(
                "accuse",
                target_id=top_id,
                rationale=f"[{self.name}] Accusing {name} ({beliefs.confidence:.0%} posterior, {len(core_contra)} contradiction(s)).",
            )
        if obs.turn >= obs.max_turns:
            if self.profile.allow_inconclusive and (
                top_id is None or beliefs.confidence < max(0.45, self.profile.accuse_threshold - 0.15)
            ):
                return PlannedAction("inconclusive", rationale=f"[{self.name}] Final turn reached with insufficient confidence ({beliefs.confidence:.0%}).")
            return PlannedAction("accuse", target_id=top_id, rationale=f"[{self.name}] Final-turn accusation ({beliefs.confidence:.0%}).")
        return None


class MinimaxDetectiveAI(_GameTreeDetectiveBase):
    """Minimax Detective AI with Alpha-Beta Pruning against an adversarial Suspect/Culprit."""

    name = "Minimax (Alpha-Beta)"

    def evaluate_beliefs(self, obs: DetectiveObservation) -> DetectiveBeliefState:
        beliefs = _compute_bayesian_beliefs(self, obs, "Minimax Alpha-Beta")
        beliefs.diagnostics = dict(self.last_diagnostics)
        return beliefs

    def choose_action(self, obs: DetectiveObservation) -> PlannedAction:
        beliefs = self.evaluate_beliefs(obs)
        search_res = self.planner.plan(obs, beliefs, self.search_strategy)
        accuse_act = self._ready_to_accuse(obs, beliefs)
        if accuse_act is not None:
            self.last_diagnostics = {
                "model": self.name,
                "search": SEARCH_STRATEGY_LABELS[self.search_strategy],
                "nodes_expanded": search_res.nodes_expanded,
                "frontier_size": search_res.frontier_size,
                "path_preview": search_res.path_preview,
                "tree_nodes": 1,
                "pruned_branches": 0,
                "tree_value": 100.0,
            }
            return accuse_act

        cands = self._build_candidates(obs, beliefs, search_res)
        root = self._base_tree_state(obs, beliefs)
        nodes_eval = 0
        pruned = 0

        def min_value(st: _TreeState, alpha: float, beta: float, depth: int) -> float:
            nonlocal nodes_eval, pruned
            nodes_eval += 1
            if depth == 0:
                return st.utility()
            # Adversarial MIN responses: (1) Suspect deflects/evades, (2) Suspect conceals secret, (3) Suspect challenges
            min_responses = [
                _TreeState(max(0.05, st.top_confidence - 0.05 * self.profile.suspect_evasion_skill), st.entropy + 0.08, st.examined_count, st.contradictions, st.unsearched_locs, st.unexamined_evs, st.evasion_penalty + 0.4),
                _TreeState(max(0.05, st.top_confidence - 0.03), st.entropy + 0.05, st.examined_count, st.contradictions, st.unsearched_locs, st.unexamined_evs, st.evasion_penalty + 0.2),
                _TreeState(st.top_confidence, st.entropy + 0.02, st.examined_count, st.contradictions, st.unsearched_locs, st.unexamined_evs, st.evasion_penalty + 0.1),
            ]
            v = float("inf")
            for idx, mst in enumerate(min_responses):
                v = min(v, mst.utility())
                if v <= alpha:
                    pruned += len(min_responses) - idx - 1
                    return v
                beta = min(beta, v)
            return v

        alpha = float("-inf")
        beta = float("inf")
        best_val = float("-inf")
        best_act = cands[0][1]

        for tag, act in cands:
            child = self._apply_max_step(root, tag, obs, act)
            val = min_value(child, alpha, beta, depth=1)
            if search_res.best_action is not None and (act.action_type, act.target_id) == (search_res.best_action.action_type, search_res.best_action.target_id):
                val += 2.5  # tie-break in favor of selected search strategy path
            if val > best_val:
                best_val = val
                best_act = act
            alpha = max(alpha, best_val)

        self.last_diagnostics = {
            "model": self.name,
            "search": SEARCH_STRATEGY_LABELS[self.search_strategy],
            "nodes_expanded": search_res.nodes_expanded,
            "frontier_size": search_res.frontier_size,
            "path_preview": search_res.path_preview,
            "tree_nodes": nodes_eval,
            "pruned_branches": pruned,
            "tree_value": round(best_val, 2),
        }
        return PlannedAction(
            best_act.action_type,
            target_id=best_act.target_id,
            secondary_id=best_act.secondary_id,
            rationale=f"[Minimax α-β | U={best_val:.1f}, pruned={pruned}] {best_act.rationale}",
        )


class ExpectimaxDetectiveAI(_GameTreeDetectiveBase):
    """Expectimax Detective AI modeling stochastic suspect & evidence CHANCE nodes."""

    name = "Expectimax"

    def evaluate_beliefs(self, obs: DetectiveObservation) -> DetectiveBeliefState:
        beliefs = _compute_bayesian_beliefs(self, obs, "Expectimax")
        beliefs.diagnostics = dict(self.last_diagnostics)
        return beliefs

    def choose_action(self, obs: DetectiveObservation) -> PlannedAction:
        beliefs = self.evaluate_beliefs(obs)
        search_res = self.planner.plan(obs, beliefs, self.search_strategy)
        accuse_act = self._ready_to_accuse(obs, beliefs)
        if accuse_act is not None:
            self.last_diagnostics = {
                "model": self.name,
                "search": SEARCH_STRATEGY_LABELS[self.search_strategy],
                "nodes_expanded": search_res.nodes_expanded,
                "frontier_size": search_res.frontier_size,
                "path_preview": search_res.path_preview,
                "tree_nodes": 1,
                "chance_branches": 0,
                "tree_value": 100.0,
            }
            return accuse_act

        cands = self._build_candidates(obs, beliefs, search_res)
        root = self._base_tree_state(obs, beliefs)
        nodes_eval = 0
        chance_branches = 0

        best_val = float("-inf")
        best_act = cands[0][1]

        for tag, act in cands:
            base_child = self._apply_max_step(root, tag, obs, act)
            # CHANCE node over 3 stochastic outcomes: breakthrough, normal, red-herring/evasion
            p_break = 0.45 if act.action_type in ("present_evidence", "examine_evidence") else 0.25
            p_evade = 0.20 + 0.20 * self.profile.suspect_deflect_prob
            p_norm = max(0.10, 1.0 - p_break - p_evade)
            norm_sum = p_break + p_evade + p_norm
            outcomes = [
                (p_break / norm_sum, _TreeState(min(0.99, base_child.top_confidence + 0.08), max(0.05, base_child.entropy - 0.15), base_child.examined_count, base_child.contradictions + 1, base_child.unsearched_locs, base_child.unexamined_evs, base_child.evasion_penalty)),
                (p_norm / norm_sum, base_child),
                (p_evade / norm_sum, _TreeState(max(0.05, base_child.top_confidence - 0.04), base_child.entropy + 0.06, base_child.examined_count, base_child.contradictions, base_child.unsearched_locs, base_child.unexamined_evs, base_child.evasion_penalty + 0.3)),
            ]
            exp_val = 0.0
            for prob, ost in outcomes:
                nodes_eval += 1
                chance_branches += 1
                exp_val += prob * ost.utility()
            if search_res.best_action is not None and (act.action_type, act.target_id) == (search_res.best_action.action_type, search_res.best_action.target_id):
                exp_val += 2.5
            if exp_val > best_val:
                best_val = exp_val
                best_act = act

        self.last_diagnostics = {
            "model": self.name,
            "search": SEARCH_STRATEGY_LABELS[self.search_strategy],
            "nodes_expanded": search_res.nodes_expanded,
            "frontier_size": search_res.frontier_size,
            "path_preview": search_res.path_preview,
            "tree_nodes": nodes_eval,
            "chance_branches": chance_branches,
            "tree_value": round(best_val, 2),
        }
        return PlannedAction(
            best_act.action_type,
            target_id=best_act.target_id,
            secondary_id=best_act.secondary_id,
            rationale=f"[Expectimax | E[U]={best_val:.1f}] {best_act.rationale}",
        )


class ExpectiminimaxDetectiveAI(_GameTreeDetectiveBase):
    """Expectiminimax Detective AI combining MAX (Detective), CHANCE (Evidence), and MIN (Suspect)."""

    name = "Expectiminimax"

    def evaluate_beliefs(self, obs: DetectiveObservation) -> DetectiveBeliefState:
        beliefs = _compute_bayesian_beliefs(self, obs, "Expectiminimax")
        beliefs.diagnostics = dict(self.last_diagnostics)
        return beliefs

    def choose_action(self, obs: DetectiveObservation) -> PlannedAction:
        beliefs = self.evaluate_beliefs(obs)
        search_res = self.planner.plan(obs, beliefs, self.search_strategy)
        accuse_act = self._ready_to_accuse(obs, beliefs)
        if accuse_act is not None:
            self.last_diagnostics = {
                "model": self.name,
                "search": SEARCH_STRATEGY_LABELS[self.search_strategy],
                "nodes_expanded": search_res.nodes_expanded,
                "frontier_size": search_res.frontier_size,
                "path_preview": search_res.path_preview,
                "tree_nodes": 1,
                "chance_branches": 0,
                "tree_value": 100.0,
            }
            return accuse_act

        cands = self._build_candidates(obs, beliefs, search_res)
        root = self._base_tree_state(obs, beliefs)
        nodes_eval = 0
        chance_branches = 0

        best_val = float("-inf")
        best_act = cands[0][1]

        for tag, act in cands:
            max_child = self._apply_max_step(root, tag, obs, act)
            # Layer 2: CHANCE (High-reliability verification vs Partial/Red-herring)
            p_rel = 0.70 if act.action_type in ("examine_evidence", "present_evidence") else 0.55
            chance_outcomes = [
                (p_rel, max_child),
                (1.0 - p_rel, _TreeState(max(0.05, max_child.top_confidence - 0.05), max_child.entropy + 0.08, max_child.examined_count, max_child.contradictions, max_child.unsearched_locs, max_child.unexamined_evs, max_child.evasion_penalty)),
            ]
            exp_min_val = 0.0
            for prob, cst in chance_outcomes:
                chance_branches += 1
                # Layer 3: MIN (Adversarial Suspect counter-move)
                min_options = [
                    _TreeState(max(0.05, cst.top_confidence - 0.04 * self.profile.suspect_evasion_skill), cst.entropy + 0.06, cst.examined_count, cst.contradictions, cst.unsearched_locs, cst.unexamined_evs, cst.evasion_penalty + 0.35),
                    _TreeState(cst.top_confidence, cst.entropy + 0.02, cst.examined_count, cst.contradictions, cst.unsearched_locs, cst.unexamined_evs, cst.evasion_penalty + 0.15),
                ]
                nodes_eval += len(min_options)
                worst_case = min(m.utility() for m in min_options)
                exp_min_val += prob * worst_case

            if search_res.best_action is not None and (act.action_type, act.target_id) == (search_res.best_action.action_type, search_res.best_action.target_id):
                exp_min_val += 2.5
            if exp_min_val > best_val:
                best_val = exp_min_val
                best_act = act

        self.last_diagnostics = {
            "model": self.name,
            "search": SEARCH_STRATEGY_LABELS[self.search_strategy],
            "nodes_expanded": search_res.nodes_expanded,
            "frontier_size": search_res.frontier_size,
            "path_preview": search_res.path_preview,
            "tree_nodes": nodes_eval,
            "chance_branches": chance_branches,
            "tree_value": round(best_val, 2),
        }
        return PlannedAction(
            best_act.action_type,
            target_id=best_act.target_id,
            secondary_id=best_act.secondary_id,
            rationale=f"[Expectiminimax | E[Min]={best_val:.1f}] {best_act.rationale}",
        )
