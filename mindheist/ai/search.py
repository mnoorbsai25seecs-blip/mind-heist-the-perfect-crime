"""CS-272 Uninformed and Informed Search algorithms over investigation state space."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import math
from typing import Iterable

from mindheist.ai.detective_base import PlannedAction
from mindheist.config import QuestionStyle, SearchStrategy, SEARCH_STRATEGY_LABELS
from mindheist.models import DetectiveBeliefState, DetectiveObservation


@dataclass(frozen=True)
class _SimState:
    """Compact observable investigation state for graph search (no hidden truth)."""

    searched_locs: frozenset[str]
    discovered_evs: frozenset[str]
    examined_evs: frozenset[str]
    presented_pairs: frozenset[tuple[str, str]]
    questioned_suspects: frozenset[str]
    expected_contradictions: float
    expected_info_score: float

    def key(self) -> tuple:
        return (
            self.searched_locs,
            self.examined_evs,
            self.presented_pairs,
            self.questioned_suspects,
        )


@dataclass
class SearchResult:
    """Outcome and diagnostics of a graph search over legal investigation actions."""

    strategy: SearchStrategy
    best_action: PlannedAction | None
    nodes_expanded: int = 0
    frontier_size: int = 0
    max_depth_reached: int = 0
    path_preview: list[str] = field(default_factory=list)
    cost_g: float = 0.0
    heuristic_h: float = 0.0
    total_f: float = 0.0

    def summary_line(self) -> str:
        label = SEARCH_STRATEGY_LABELS.get(self.strategy, self.strategy.value)
        path_str = " -> ".join(self.path_preview[:3]) if self.path_preview else "Direct"
        return (
            f"{label}: expanded {self.nodes_expanded} nodes, frontier {self.frontier_size}, "
            f"f={self.total_f:.2f} (g={self.cost_g:.2f}, h={self.heuristic_h:.2f}) | Path: {path_str}"
        )


class InvestigationSearchPlanner:
    """Plans multi-step investigation paths using BFS, DFS, UCS, Greedy, or A*."""

    def __init__(self, max_depth: int = 3, max_nodes: int = 48) -> None:
        self.max_depth = max_depth
        self.max_nodes = max_nodes

    @staticmethod
    def _initial_sim_state(obs: DetectiveObservation, beliefs: DetectiveBeliefState) -> _SimState:
        core_contra = sum(
            1.0
            for c in obs.contradictions
            if not obs.case.evidence_catalog[c.evidence_id].is_red_herring
        )
        info_score = len(obs.examined_evidence) * 1.0 + core_contra * 1.5 + beliefs.confidence * 2.0
        return _SimState(
            searched_locs=frozenset(obs.searched_locations),
            discovered_evs=frozenset(obs.discovered_evidence),
            examined_evs=frozenset(obs.examined_evidence),
            presented_pairs=frozenset(obs.presented_pairs),
            questioned_suspects=frozenset(
                sid for sid, cnt in obs.questioned_counts.items() if cnt > 0
            ),
            expected_contradictions=core_contra,
            expected_info_score=info_score,
        )

    @staticmethod
    def _heuristic(state: _SimState, obs: DetectiveObservation, beliefs: DetectiveBeliefState) -> float:
        """Admissible/consistent uncertainty & remaining proof gap heuristic h(n)."""
        entropy = -sum(p * math.log2(max(p, 1e-9)) for p in beliefs.suspicion.values()) if beliefs.suspicion else 2.3
        target_info = 5.5 + max(0.0, entropy - 1.0)
        gap = max(0.0, target_info - state.expected_info_score)
        contra_gap = max(0.0, 1.0 - state.expected_contradictions) * 0.9
        return round(gap * 0.55 + contra_gap, 3)

    @staticmethod
    def _is_goal(state: _SimState, depth: int) -> bool:
        return depth >= 1 and state.expected_info_score >= 5.5 and state.expected_contradictions >= 1.0

    @staticmethod
    def _successors(
        state: _SimState,
        obs: DetectiveObservation,
        beliefs: DetectiveBeliefState,
    ) -> Iterable[tuple[PlannedAction, str, float, _SimState]]:
        ranked_suspects = sorted(
            obs.case.suspects,
            key=lambda s: beliefs.suspicion.get(s.id, 0.0),
            reverse=True,
        )

        # 1. Examine discovered but unexamined evidence (cost 0.8)
        unexamined = [
            obs.case.evidence_catalog[eid]
            for eid in sorted(state.discovered_evs)
            if eid not in state.examined_evs
        ]
        for ev in sorted(unexamined, key=lambda e: e.reliability * e.relevance_weight, reverse=True)[:2]:
            info_gain = 0.25 if ev.is_red_herring else (1.15 * ev.reliability * max(0.3, ev.relevance_weight))
            contra_gain = 0.35 if ev.contradicts_claim_ids and not ev.is_red_herring else 0.0
            ns = _SimState(
                searched_locs=state.searched_locs,
                discovered_evs=state.discovered_evs,
                examined_evs=state.examined_evs | {ev.id},
                presented_pairs=state.presented_pairs,
                questioned_suspects=state.questioned_suspects,
                expected_contradictions=state.expected_contradictions + contra_gain,
                expected_info_score=state.expected_info_score + info_gain,
            )
            act = PlannedAction(
                "examine_evidence",
                target_id=ev.id,
                rationale=f"Examine '{ev.name}' (rel {ev.reliability:.0%}) to verify leads.",
            )
            yield act, f"Examine {ev.name}", 0.8, ns

        # 2. Present examined evidence to top suspects (cost 0.9)
        for s in ranked_suspects[:2]:
            for eid in sorted(state.examined_evs):
                ev = obs.case.evidence_catalog[eid]
                if (s.id, eid) in state.presented_pairs or ev.is_red_herring:
                    continue
                if s.id in ev.implicated_suspect_ids or ev.contradicts_claim_ids:
                    ns = _SimState(
                        searched_locs=state.searched_locs,
                        discovered_evs=state.discovered_evs,
                        examined_evs=state.examined_evs,
                        presented_pairs=state.presented_pairs | {(s.id, eid)},
                        questioned_suspects=state.questioned_suspects,
                        expected_contradictions=state.expected_contradictions + 0.85,
                        expected_info_score=state.expected_info_score + 1.35,
                    )
                    act = PlannedAction(
                        "present_evidence",
                        target_id=s.id,
                        secondary_id=eid,
                        rationale=f"Present '{ev.name}' to {s.name} to test for contradiction.",
                    )
                    yield act, f"Present {ev.name}->{s.name.split()[0]}", 0.9, ns
                    break

        # 3. Search unsearched locations (cost 1.0)
        unsearched = [loc for loc in obs.case.locations if loc.id not in state.searched_locs]
        for loc in sorted(
            unsearched,
            key=lambda l: sum(1 for eid in l.evidence_ids if eid not in state.discovered_evs),
            reverse=True,
        )[:2]:
            new_evs = frozenset(loc.evidence_ids)
            gain = 0.65 * len([eid for eid in loc.evidence_ids if eid not in state.discovered_evs])
            ns = _SimState(
                searched_locs=state.searched_locs | {loc.id},
                discovered_evs=state.discovered_evs | new_evs,
                examined_evs=state.examined_evs,
                presented_pairs=state.presented_pairs,
                questioned_suspects=state.questioned_suspects,
                expected_contradictions=state.expected_contradictions,
                expected_info_score=state.expected_info_score + gain,
            )
            act = PlannedAction(
                "search_location",
                target_id=loc.id,
                rationale=f"Search {loc.name} for undiscovered physical/digital clues.",
            )
            yield act, f"Search {loc.name}", 1.0, ns

        # 4. Interrogate top un-questioned or leading suspect (cost 1.1)
        for s in ranked_suspects[:2]:
            if s.id not in state.questioned_suspects:
                style = QuestionStyle.CONFRONT if state.expected_contradictions >= 1.0 else QuestionStyle.PRESS
                ns = _SimState(
                    searched_locs=state.searched_locs,
                    discovered_evs=state.discovered_evs,
                    examined_evs=state.examined_evs,
                    presented_pairs=state.presented_pairs,
                    questioned_suspects=state.questioned_suspects | {s.id},
                    expected_contradictions=state.expected_contradictions + 0.2,
                    expected_info_score=state.expected_info_score + 0.75,
                )
                act = PlannedAction(
                    "interrogate",
                    target_id=s.id,
                    secondary_id=style.value,
                    rationale=f"Interrogate {s.name} ({style.value}) to gather verifiable claims.",
                )
                yield act, f"Interrogate {s.name.split()[0]}", 1.1, ns
                break

    def plan(
        self,
        obs: DetectiveObservation,
        beliefs: DetectiveBeliefState,
        strategy: SearchStrategy,
    ) -> SearchResult:
        start = self._initial_sim_state(obs, beliefs)
        h0 = self._heuristic(start, obs, beliefs)

        if strategy == SearchStrategy.BFS:
            return self._run_uninformed(obs, beliefs, start, h0, strategy, use_stack=False)
        if strategy == SearchStrategy.DFS:
            return self._run_uninformed(obs, beliefs, start, h0, strategy, use_stack=True)
        return self._run_best_first(obs, beliefs, start, h0, strategy)

    def _run_uninformed(
        self,
        obs: DetectiveObservation,
        beliefs: DetectiveBeliefState,
        start: _SimState,
        h0: float,
        strategy: SearchStrategy,
        use_stack: bool,
    ) -> SearchResult:
        # Item: (state, depth, g_cost, first_action, path)
        frontier: deque[tuple[_SimState, int, float, PlannedAction | None, list[str]]] = deque()
        frontier.append((start, 0, 0.0, None, []))
        visited: set[tuple] = {start.key()}
        expanded = 0
        max_depth_seen = 0
        best_fallback: tuple[float, float, PlannedAction | None, list[str]] = (-1e9, 0.0, None, [])

        while frontier and expanded < self.max_nodes:
            state, depth, g, first_act, path = frontier.pop() if use_stack else frontier.popleft()
            expanded += 1
            max_depth_seen = max(max_depth_seen, depth)

            if first_act is not None:
                score = state.expected_info_score - 0.15 * g
                if score > best_fallback[0]:
                    best_fallback = (score, g, first_act, path)
                if self._is_goal(state, depth):
                    h = self._heuristic(state, obs, beliefs)
                    return SearchResult(
                        strategy=strategy,
                        best_action=first_act,
                        nodes_expanded=expanded,
                        frontier_size=len(frontier),
                        max_depth_reached=max_depth_seen,
                        path_preview=path,
                        cost_g=g,
                        heuristic_h=h,
                        total_f=round(g + h, 3),
                    )

            if depth >= self.max_depth:
                continue

            succs = list(self._successors(state, obs, beliefs))
            if use_stack:
                succs.reverse()
            for act, label, step_cost, ns in succs:
                k = ns.key()
                if k in visited:
                    continue
                visited.add(k)
                fa = first_act if first_act is not None else act
                frontier.append((ns, depth + 1, g + step_cost, fa, path + [label]))

        _, best_g, best_act, best_path = best_fallback
        h = h0 if best_act is None else max(0.0, h0 - 0.5)
        return SearchResult(
            strategy=strategy,
            best_action=best_act,
            nodes_expanded=expanded,
            frontier_size=len(frontier),
            max_depth_reached=max_depth_seen,
            path_preview=best_path,
            cost_g=round(best_g, 3),
            heuristic_h=round(h, 3),
            total_f=round(best_g + h, 3),
        )

    def _run_best_first(
        self,
        obs: DetectiveObservation,
        beliefs: DetectiveBeliefState,
        start: _SimState,
        h0: float,
        strategy: SearchStrategy,
    ) -> SearchResult:
        # Priority queue item: (priority, tie_id, state, depth, g_cost, h_cost, first_action, path)
        counter = 0
        pq: list[tuple[float, int, _SimState, int, float, float, PlannedAction | None, list[str]]] = []
        init_p = 0.0 if strategy == SearchStrategy.UCS else h0
        heapq.heappush(pq, (init_p, counter, start, 0, 0.0, h0, None, []))
        best_g_seen: dict[tuple, float] = {start.key(): 0.0}
        expanded = 0
        max_depth_seen = 0
        best_fallback: tuple[float, float, float, PlannedAction | None, list[str]] = (-1e9, 0.0, h0, None, [])

        while pq and expanded < self.max_nodes:
            _, _, state, depth, g, h, first_act, path = heapq.heappop(pq)
            expanded += 1
            max_depth_seen = max(max_depth_seen, depth)

            if first_act is not None:
                score = state.expected_info_score - 0.2 * g
                if score > best_fallback[0]:
                    best_fallback = (score, g, h, first_act, path)
                if self._is_goal(state, depth):
                    return SearchResult(
                        strategy=strategy,
                        best_action=first_act,
                        nodes_expanded=expanded,
                        frontier_size=len(pq),
                        max_depth_reached=max_depth_seen,
                        path_preview=path,
                        cost_g=round(g, 3),
                        heuristic_h=round(h, 3),
                        total_f=round(g + h, 3),
                    )

            if depth >= self.max_depth:
                continue

            for act, label, step_cost, ns in self._successors(state, obs, beliefs):
                ng = g + step_cost
                k = ns.key()
                if k in best_g_seen and best_g_seen[k] <= ng:
                    continue
                best_g_seen[k] = ng
                nh = self._heuristic(ns, obs, beliefs)
                if strategy == SearchStrategy.UCS:
                    prio = ng
                elif strategy == SearchStrategy.GREEDY:
                    prio = nh
                else:  # A*
                    prio = ng + nh
                counter += 1
                fa = first_act if first_act is not None else act
                heapq.heappush(pq, (prio, counter, ns, depth + 1, ng, nh, fa, path + [label]))

        _, best_g, best_h, best_act, best_path = best_fallback
        return SearchResult(
            strategy=strategy,
            best_action=best_act,
            nodes_expanded=expanded,
            frontier_size=len(pq),
            max_depth_reached=max_depth_seen,
            path_preview=best_path,
            cost_g=round(best_g, 3),
            heuristic_h=round(best_h, 3),
            total_f=round(best_g + best_h, 3),
        )
