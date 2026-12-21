"""Abstract base interface for Detective AI agents (strictly public-info only)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import random

from mindheist.ai.difficulty import DifficultyProfile, get_difficulty_profile
from mindheist.config import Difficulty, QuestionStyle, SearchStrategy
from mindheist.models import DetectiveBeliefState, DetectiveObservation


@dataclass(frozen=True)
class PlannedAction:
    """A legal investigation action chosen by a Detective AI."""

    action_type: str  # "search_location", "examine_evidence", "interrogate", "present_evidence", "accuse", "inconclusive"
    target_id: str | None = None
    secondary_id: str | None = None  # e.g., evidence_id for present_evidence, or QuestionStyle for interrogate
    rationale: str = ""


class BaseDetectiveAI(ABC):
    """Base class for all Detective AI strategies.

    Security/Fairness invariant:
    Subclasses only ever receive `DetectiveObservation`, which contains `PublicCaseInfo`
    and discovered/observed facts — never `CaseTruth` or `culprit_id`.
    """

    name: str = "Base Detective AI"

    def __init__(
        self,
        difficulty: Difficulty = Difficulty.MEDIUM,
        seed: int = 42,
        search_strategy: SearchStrategy = SearchStrategy.ASTAR,
    ) -> None:
        self.difficulty = difficulty
        self.profile: DifficultyProfile = get_difficulty_profile(difficulty)
        self.rng = random.Random(seed)
        self.search_strategy = search_strategy

    @abstractmethod
    def evaluate_beliefs(self, obs: DetectiveObservation) -> DetectiveBeliefState:
        """Compute current suspect suspicion distribution and reasoning summary."""

    @abstractmethod
    def choose_action(self, obs: DetectiveObservation) -> PlannedAction:
        """Select the next legal investigation action given current observations."""

    @staticmethod
    def _normalize_scores(raw: dict[str, float]) -> dict[str, float]:
        if not raw:
            return {}
        min_v = min(raw.values())
        shifted = {k: max(0.05, v - min_v + 0.1) for k, v in raw.items()}
        total = sum(shifted.values())
        return {k: round(v / total, 4) for k, v in shifted.items()}
