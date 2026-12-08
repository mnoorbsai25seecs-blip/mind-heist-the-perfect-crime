"""Difficulty profiles governing both Detective AI and Suspect AI behavior."""

from __future__ import annotations

from dataclasses import dataclass

from mindheist.config import Difficulty


@dataclass(frozen=True)
class DifficultyProfile:
    """Behavioral parameters for Easy, Medium, and Hard AI."""

    difficulty: Difficulty
    label: str
    description: str
    # Detective AI parameters
    observation_noise: float       # Random noise injected into belief updates
    overlook_evidence_prob: float  # Chance of missing an unexamined clue or suboptimal location
    reliability_weighting: float   # 0.0 = ignores reliability, 1.0 = full Bayesian weighting
    contradiction_weight: float    # Weight given to detected contradictions
    accuse_threshold: float        # Posterior / score threshold to accuse
    min_examined_before_accuse: int
    allow_inconclusive: bool
    # Suspect AI parameters
    suspect_evasion_skill: float   # Higher = harder to rattle on friendly/press questions
    suspect_deflect_prob: float    # Chance culprit deflects when pressured without hard proof


PROFILES: dict[Difficulty, DifficultyProfile] = {
    Difficulty.EASY: DifficultyProfile(
        difficulty=Difficulty.EASY,
        label="Easy",
        description="Simpler reasoning, occasional overlooked leads, and less guarded suspects.",
        observation_noise=0.28,
        overlook_evidence_prob=0.25,
        reliability_weighting=0.25,
        contradiction_weight=0.70,
        accuse_threshold=0.42,
        min_examined_before_accuse=2,
        allow_inconclusive=False,
        suspect_evasion_skill=0.25,
        suspect_deflect_prob=0.20,
    ),
    Difficulty.MEDIUM: DifficultyProfile(
        difficulty=Difficulty.MEDIUM,
        label="Medium",
        description="Balanced investigation, reliable contradiction checks, and adaptive suspects.",
        observation_noise=0.10,
        overlook_evidence_prob=0.08,
        reliability_weighting=0.75,
        contradiction_weight=1.20,
        accuse_threshold=0.58,
        min_examined_before_accuse=3,
        allow_inconclusive=True,
        suspect_evasion_skill=0.55,
        suspect_deflect_prob=0.45,
    ),
    Difficulty.HARD: DifficultyProfile(
        difficulty=Difficulty.HARD,
        label="Hard",
        description="Strategic information-gain search, strict proof thresholds, and cunning suspects.",
        observation_noise=0.02,
        overlook_evidence_prob=0.0,
        reliability_weighting=1.00,
        contradiction_weight=1.65,
        accuse_threshold=0.70,
        min_examined_before_accuse=4,
        allow_inconclusive=True,
        suspect_evasion_skill=0.85,
        suspect_deflect_prob=0.75,
    ),
}


def get_difficulty_profile(difficulty: Difficulty) -> DifficultyProfile:
    return PROFILES[difficulty]
