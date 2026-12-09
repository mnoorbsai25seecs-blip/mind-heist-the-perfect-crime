"""Persistent tabular Q-learning, experience replay, and strategy memory."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any

from mindheist.config import AI_MEMORY_FILE, Difficulty
from mindheist.models import DetectiveBeliefState, DetectiveObservation

LEARNING_MODEL_VERSION = "2.0.0"

ACTION_KEYS = (
    "search_high_info",
    "examine_best",
    "present_contradict",
    "interrogate_press",
    "interrogate_friendly",
    "interrogate_confront",
    "accuse_top",
)


def encode_observation_state(obs: DetectiveObservation, beliefs: DetectiveBeliefState) -> str:
    """Encode public observation + beliefs into a compact discrete state key (no hidden truth)."""
    if obs.turn <= 4:
        phase = "early"
    elif obs.turn <= 9:
        phase = "mid"
    else:
        phase = "late"

    unexamined = 1 if any(eid not in obs.examined_evidence for eid in obs.discovered_evidence) else 0
    core_contra = sum(
        1 for c in obs.contradictions if not obs.case.evidence_catalog[c.evidence_id].is_red_herring
    )
    contra_bucket = "2+" if core_contra >= 2 else str(core_contra)

    if beliefs.confidence >= 0.70:
        conf_bucket = "high"
    elif beliefs.confidence >= 0.45:
        conf_bucket = "med"
    else:
        conf_bucket = "low"

    evasion_bucket = "1+" if any(v > 0 for v in obs.suspect_evasion_flags.values()) else "0"
    return f"{phase}|u{unexamined}|c{contra_bucket}|{conf_bucket}|e{evasion_bucket}"


@dataclass
class LearningMemory:
    """Lightweight persistent Q-table and strategy statistics."""

    model_version: str = LEARNING_MODEL_VERSION
    total_episodes: int = 0
    total_player_games: int = 0
    last_trained_at: str = "Never"
    loaded_from_disk: bool = False
    corrupted_recovered: bool = False

    q_table: dict[str, dict[str, float]] = field(default_factory=dict)
    strategy_stats: dict[str, dict[str, int]] = field(
        default_factory=lambda: {k: {"uses": 0, "successes": 0, "failures": 0} for k in ACTION_KEYS}
    )
    difficulty_stats: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            d.value: {"episodes": 0, "correct": 0, "false_acc": 0, "inconclusive": 0, "total_actions": 0}
            for d in Difficulty
        }
    )
    player_adaptation: dict[str, int] = field(
        default_factory=lambda: {
            "evasive_responses": 0,
            "truthful_responses": 0,
            "challenges": 0,
            "concealed_secrets": 0,
        }
    )
    replay_buffer: deque[tuple[str, str, float, str, bool]] = field(
        default_factory=lambda: deque(maxlen=250)
    )

    def get_q(self, state: str, action: str) -> float:
        return self.q_table.get(state, {}).get(action, 0.0)

    def best_action(self, state: str, legal_actions: list[str]) -> tuple[str, float]:
        if not legal_actions:
            return ACTION_KEYS[0], 0.0
        best_a = max(legal_actions, key=lambda a: self.get_q(state, a))
        return best_a, self.get_q(state, best_a)

    def update_q(
        self,
        state: str,
        action: str,
        reward: float,
        next_state: str,
        done: bool,
        alpha: float = 0.25,
        gamma: float = 0.85,
        record_replay: bool = True,
    ) -> None:
        if state not in self.q_table:
            self.q_table[state] = {a: 0.0 for a in ACTION_KEYS}
        old_q = self.q_table[state].get(action, 0.0)
        if done:
            target = reward
        else:
            next_max = max(self.q_table.get(next_state, {a: 0.0 for a in ACTION_KEYS}).values())
            target = reward + gamma * next_max
        self.q_table[state][action] = round(old_q + alpha * (target - old_q), 4)

        if record_replay:
            self.replay_buffer.append((state, action, reward, next_state, done))

    def replay_step(self, batch_size: int = 8, seed: int = 0) -> None:
        if len(self.replay_buffer) < 4:
            return
        rng = random.Random(seed + self.total_episodes)
        sample = rng.sample(list(self.replay_buffer), min(batch_size, len(self.replay_buffer)))
        for s, a, r, ns, done in sample:
            self.update_q(s, a, r, ns, done, alpha=0.12, record_replay=False)

    def record_episode_outcome(
        self,
        difficulty: Difficulty,
        outcome: str,
        actions_taken: int,
        actions_used: list[str],
        is_player_game: bool = False,
    ) -> None:
        if is_player_game:
            self.total_player_games += 1
        else:
            self.total_episodes += 1
        self.last_trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        d_stat = self.difficulty_stats[difficulty.value]
        d_stat["episodes"] += 1
        d_stat["total_actions"] += actions_taken
        if outcome == "correct":
            d_stat["correct"] += 1
        elif outcome == "false_accusation":
            d_stat["false_acc"] += 1
        else:
            d_stat["inconclusive"] += 1

        for act in actions_used:
            st = self.strategy_stats.setdefault(act, {"uses": 0, "successes": 0, "failures": 0})
            st["uses"] += 1
            if outcome == "correct":
                st["successes"] += 1
            elif outcome == "false_accusation":
                st["failures"] += 1

    def record_player_behavior(self, response_type: str) -> None:
        key_map = {
            "evasive": "evasive_responses",
            "truth": "truthful_responses",
            "challenge": "challenges",
            "conceal_secret": "concealed_secrets",
        }
        k = key_map.get(response_type)
        if k:
            self.player_adaptation[k] = self.player_adaptation.get(k, 0) + 1

    def overall_accuracy(self) -> float:
        total_ep = sum(d["episodes"] for d in self.difficulty_stats.values())
        if total_ep == 0:
            return 0.0
        total_ok = sum(d["correct"] for d in self.difficulty_stats.values())
        return total_ok / total_ep

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "total_episodes": self.total_episodes,
            "total_player_games": self.total_player_games,
            "last_trained_at": self.last_trained_at,
            "q_table": self.q_table,
            "strategy_stats": self.strategy_stats,
            "difficulty_stats": self.difficulty_stats,
            "player_adaptation": self.player_adaptation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LearningMemory:
        mem = cls()
        mem.model_version = str(data.get("model_version", LEARNING_MODEL_VERSION))
        mem.total_episodes = int(data.get("total_episodes", 0))
        mem.total_player_games = int(data.get("total_player_games", 0))
        mem.last_trained_at = str(data.get("last_trained_at", "Never"))
        raw_q = data.get("q_table", {})
        if isinstance(raw_q, dict):
            mem.q_table = {
                str(s): {str(a): float(v) for a, v in acts.items()}
                for s, acts in raw_q.items()
                if isinstance(acts, dict)
            }
        raw_strat = data.get("strategy_stats", {})
        if isinstance(raw_strat, dict):
            for k in ACTION_KEYS:
                if k in raw_strat and isinstance(raw_strat[k], dict):
                    mem.strategy_stats[k] = {
                        "uses": int(raw_strat[k].get("uses", 0)),
                        "successes": int(raw_strat[k].get("successes", 0)),
                        "failures": int(raw_strat[k].get("failures", 0)),
                    }
        raw_diff = data.get("difficulty_stats", {})
        if isinstance(raw_diff, dict):
            for d in Difficulty:
                if d.value in raw_diff and isinstance(raw_diff[d.value], dict):
                    for fld in ("episodes", "correct", "false_acc", "inconclusive", "total_actions"):
                        mem.difficulty_stats[d.value][fld] = int(raw_diff[d.value].get(fld, 0))
        raw_pa = data.get("player_adaptation", {})
        if isinstance(raw_pa, dict):
            for k in mem.player_adaptation:
                mem.player_adaptation[k] = int(raw_pa.get(k, 0))
        mem.loaded_from_disk = True
        return mem


def load_learning_memory(path: Path | None = None) -> LearningMemory:
    """Safely load learning memory, recovering cleanly if missing or corrupted."""
    target = path or AI_MEMORY_FILE
    if not target.exists():
        return LearningMemory()
    try:
        with target.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or "q_table" not in data:
            raise ValueError("Invalid learning memory schema")
        return LearningMemory.from_dict(data)
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        mem = LearningMemory()
        mem.corrupted_recovered = True
        return mem


def save_learning_memory(memory: LearningMemory, path: Path | None = None) -> Path:
    """Atomically write learning memory to disk to prevent corruption on unexpected close."""
    target = path or AI_MEMORY_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(memory.to_dict(), f, indent=2)
    tmp_path.replace(target)
    return target


def reset_learning_memory(path: Path | None = None) -> LearningMemory:
    """Reset learned Q-table and statistics and persist the fresh model."""
    mem = LearningMemory()
    save_learning_memory(mem, path)
    return mem
