"""AI agents and difficulty management."""

from mindheist.ai.baseline_ai import BaselineDetectiveAI
from mindheist.ai.detective_base import BaseDetectiveAI, PlannedAction
from mindheist.ai.difficulty import DifficultyProfile, get_difficulty_profile
from mindheist.ai.improved_ai import ImprovedDetectiveAI
from mindheist.ai.suspect_ai import SuspectAI, SuspectReply

__all__ = [
    "BaseDetectiveAI",
    "BaselineDetectiveAI",
    "DifficultyProfile",
    "ImprovedDetectiveAI",
    "PlannedAction",
    "SuspectAI",
    "SuspectReply",
    "get_difficulty_profile",
]
