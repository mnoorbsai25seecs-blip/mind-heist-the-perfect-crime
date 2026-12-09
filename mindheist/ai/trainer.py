"""Self-play reinforcement learning trainer (lightweight, batch-capable, fair)."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from mindheist.ai.improved_ai import ImprovedDetectiveAI
from mindheist.ai.learning import (
    ACTION_KEYS,
    LearningMemory,
    encode_observation_state,
    load_learning_memory,
    save_learning_memory,
)
from mindheist.ai.suspect_ai import SuspectAI
from mindheist.case_generator import generate_case
from mindheist.config import Difficulty, QuestionStyle
from mindheist.models import ContradictionRecord, DetectiveObservation


@dataclass
class TrainingProgress:
    active: bool = False
    paused: bool = False
    target_episodes: int = 30
    completed_in_session: int = 0
    target_difficulty: Difficulty = Difficulty.HARD
    last_message: str = "Ready to train."


class SelfPlayTrainer:
    """Runs simulated self-play episodes against AI suspects using strict public-info boundaries."""

    def __init__(self, memory: LearningMemory | None = None, base_seed: int = 10000) -> None:
        self.memory = memory or load_learning_memory()
        self.base_seed = base_seed
        self.progress = TrainingProgress()

    def start(self, episodes: int = 30, difficulty: Difficulty = Difficulty.HARD) -> None:
        self.progress = TrainingProgress(
            active=True,
            paused=False,
            target_episodes=episodes,
            completed_in_session=0,
            target_difficulty=difficulty,
            last_message=f"Training started ({episodes} episodes, {difficulty.value.title()}).",
        )

    def pause(self) -> None:
        if self.progress.active:
            self.progress.paused = True
            self.progress.last_message = "Training paused."

    def resume(self) -> None:
        if self.progress.active:
            self.progress.paused = False
            self.progress.last_message = "Training resumed."

    def stop(self) -> None:
        if self.progress.active:
            self.progress.active = False
            self.progress.paused = False
            save_learning_memory(self.memory)
            self.progress.last_message = f"Stopped safely after {self.progress.completed_in_session} episodes."

    def run_batch(self, batch_size: int = 5) -> bool:
        """Run up to `batch_size` episodes and yield control; returns True if still active."""
        if not self.progress.active or self.progress.paused:
            return False

        remaining = self.progress.target_episodes - self.progress.completed_in_session
        n = min(batch_size, max(0, remaining))
        for _ in range(n):
            ep_seed = self.base_seed + self.memory.total_episodes
            self.run_single_episode(
                difficulty=self.progress.target_difficulty,
                seed=ep_seed,
                epsilon=0.25 if self.memory.total_episodes < 20 else 0.10,
            )
            self.progress.completed_in_session += 1

        self.memory.replay_step(batch_size=8, seed=self.base_seed)
        save_learning_memory(self.memory)

        if self.progress.completed_in_session >= self.progress.target_episodes:
            self.progress.active = False
            self.progress.last_message = (
                f"Completed {self.progress.completed_in_session} episodes! "
                f"Overall accuracy: {self.memory.overall_accuracy():.1%}"
            )
            return False

        self.progress.last_message = (
            f"Training: {self.progress.completed_in_session}/{self.progress.target_episodes} episodes..."
        )
        return True

    def run_single_episode(
        self,
        difficulty: Difficulty = Difficulty.HARD,
        seed: int = 10000,
        epsilon: float = 0.15,
        max_turns: int = 16,
    ) -> dict[str, Any]:
        """Simulate one complete investigation episode and update Q-values from rewards."""
        bundle, _ = generate_case(seed=seed, avoid_repetition=False)
        obs = DetectiveObservation(case=bundle.public, turn=0, max_turns=max_turns)
        ai = ImprovedDetectiveAI(difficulty=difficulty, seed=seed, memory=self.memory, explore_eps=epsilon)
        suspect_ai = SuspectAI(difficulty=difficulty, seed=seed + 77)
        rng = random.Random(seed)

        trajectory: list[tuple[str, str, float, str]] = []
        actions_used: list[str] = []
        accused_id: str | None = None
        outcome = "inconclusive"

        while obs.turn < max_turns:
            beliefs = ai.evaluate_beliefs(obs)
            state = encode_observation_state(obs, beliefs)
            planned = ai.choose_action(obs)
            action_key = ai.last_action_key or "search_high_info"
            actions_used.append(action_key)

            obs.turn += 1
            step_reward = -0.15  # Slight time cost to encourage efficiency

            if planned.action_type == "search_location" and planned.target_id:
                loc = next(l for l in bundle.public.locations if l.id == planned.target_id)
                if loc.id in obs.searched_locations:
                    step_reward -= 1.5
                else:
                    obs.searched_locations.add(loc.id)
                    relevant_found = 0
                    for eid in loc.evidence_ids:
                        if eid not in obs.discovered_evidence:
                            obs.discovered_evidence.add(eid)
                            ev = bundle.public.evidence_catalog[eid]
                            if not ev.is_red_herring:
                                relevant_found += 1
                    step_reward += 1.2 * relevant_found

            elif planned.action_type == "examine_evidence" and planned.target_id:
                eid = planned.target_id
                if eid in obs.examined_evidence or eid not in obs.discovered_evidence:
                    step_reward -= 1.5
                else:
                    obs.examined_evidence.add(eid)
                    ev = bundle.public.evidence_catalog[eid]
                    step_reward += 2.0 * ev.reliability * ev.relevance_weight
                    for sid, claims in obs.revealed_claims.items():
                        for c in claims:
                            if c.id in ev.contradicts_claim_ids or c.contradicted_by_evidence_id == eid:
                                if not any(x.evidence_id == eid and x.suspect_id == sid for x in obs.contradictions):
                                    obs.contradictions.append(
                                        ContradictionRecord(eid, sid, c.id, f"{ev.name} refutes {sid}.")
                                    )
                                    step_reward += 3.0 if not ev.is_red_herring else 0.2

            elif planned.action_type == "present_evidence" and planned.target_id and planned.secondary_id:
                sid, eid = planned.target_id, planned.secondary_id
                if (sid, eid) in obs.presented_pairs:
                    step_reward -= 1.5
                else:
                    obs.presented_pairs.add((sid, eid))
                    obs.examined_evidence.add(eid)
                    ev = bundle.public.evidence_catalog[eid]
                    s_prof = next(s for s in bundle.public.suspects if s.id == sid)
                    s_priv = bundle.truth.suspect_privates[sid]
                    already = {c.id for c in obs.revealed_claims.get(sid, [])}
                    reply = suspect_ai.respond_to_evidence(s_prof, s_priv, ev, already)
                    if reply.revealed_claim:
                        obs.revealed_claims.setdefault(sid, []).append(reply.revealed_claim)
                    if reply.contradiction_triggered:
                        c_id = reply.revealed_claim.id if reply.revealed_claim else "direct"
                        if not any(x.evidence_id == eid and x.suspect_id == sid for x in obs.contradictions):
                            obs.contradictions.append(ContradictionRecord(eid, sid, c_id, f"{ev.name} contradicts {sid}."))
                            step_reward += 3.5 if not ev.is_red_herring else 0.1
                    if reply.evasive:
                        obs.suspect_evasion_flags[sid] = obs.suspect_evasion_flags.get(sid, 0) + 1

            elif planned.action_type == "interrogate" and planned.target_id:
                sid = planned.target_id
                style = QuestionStyle(planned.secondary_id) if planned.secondary_id else QuestionStyle.PRESS
                s_prof = next(s for s in bundle.public.suspects if s.id == sid)
                s_priv = bundle.truth.suspect_privates[sid]
                cnt = obs.questioned_counts.get(sid, 0)
                already = {c.id for c in obs.revealed_claims.get(sid, [])}
                reply = suspect_ai.respond_to_question(s_prof, s_priv, style, cnt, already)
                obs.questioned_counts[sid] = cnt + 1
                if reply.revealed_claim:
                    obs.revealed_claims.setdefault(sid, []).append(reply.revealed_claim)
                    step_reward += 1.0
                    for eid in obs.examined_evidence:
                        ev = bundle.public.evidence_catalog[eid]
                        if reply.revealed_claim.id in ev.contradicts_claim_ids or reply.revealed_claim.contradicted_by_evidence_id == eid:
                            if not any(x.evidence_id == eid and x.suspect_id == sid for x in obs.contradictions):
                                obs.contradictions.append(ContradictionRecord(eid, sid, reply.revealed_claim.id, f"{sid} refuted by {ev.name}."))
                                step_reward += 3.0 if not ev.is_red_herring else 0.1
                elif cnt >= 2:
                    step_reward -= 0.8
                if reply.evasive:
                    obs.suspect_evasion_flags[sid] = obs.suspect_evasion_flags.get(sid, 0) + 1

            elif planned.action_type in ("accuse", "inconclusive"):
                accused_id = planned.target_id if planned.action_type == "accuse" else None
                next_beliefs = ai.evaluate_beliefs(obs)
                next_state = encode_observation_state(obs, next_beliefs)
                trajectory.append((state, action_key, step_reward, next_state))
                break

            next_beliefs = ai.evaluate_beliefs(obs)
            next_state = encode_observation_state(obs, next_beliefs)
            trajectory.append((state, action_key, step_reward, next_state))

        # Terminal reward computed ONLY after episode finishes (never leaked during episode)
        core_contra = sum(
            1 for c in obs.contradictions if not bundle.public.evidence_catalog[c.evidence_id].is_red_herring
        )
        if accused_id is None:
            outcome = "inconclusive"
            term_reward = 1.0 if len(obs.examined_evidence) < 3 else -2.0
        elif accused_id == bundle.truth.culprit_id:
            outcome = "correct"
            if core_contra >= 1 and len(obs.examined_evidence) >= 3:
                term_reward = 12.0 + 0.4 * max(0, max_turns - obs.turn)
            else:
                # Discourage lucky early guessing without corroboration
                term_reward = 4.0
        else:
            outcome = "false_accusation"
            term_reward = -15.0

        # Backpropagate Q-updates along trajectory
        for idx, (s, a, r, ns) in enumerate(trajectory):
            is_last = idx == len(trajectory) - 1
            total_r = r + (term_reward if is_last else 0.0)
            self.memory.update_q(s, a, total_r, ns, done=is_last)

        self.memory.record_episode_outcome(
            difficulty=difficulty,
            outcome=outcome,
            actions_taken=obs.turn,
            actions_used=actions_used,
            is_player_game=False,
        )
        return {"outcome": outcome, "turns": obs.turn, "reward": round(term_reward, 2), "seed": seed}
