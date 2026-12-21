"""AI agents, difficulty management, and persistent reinforcement learning."""

from mindheist.ai.adversarial_ai import (
    ExpectimaxDetectiveAI,
    ExpectiminimaxDetectiveAI,
    MinimaxDetectiveAI,
)
from mindheist.ai.baseline_ai import BaselineDetectiveAI
from mindheist.ai.detective_base import BaseDetectiveAI, PlannedAction
from mindheist.ai.difficulty import DifficultyProfile, get_difficulty_profile
from mindheist.ai.improved_ai import ImprovedDetectiveAI
from mindheist.ai.learning import (
    ACTION_KEYS,
    LearningMemory,
    encode_observation_state,
    load_learning_memory,
    reset_learning_memory,
    save_learning_memory,
)
from mindheist.ai.search import InvestigationSearchPlanner, SearchResult
from mindheist.ai.suspect_ai import SuspectAI, SuspectReply
from mindheist.ai.trainer import SelfPlayTrainer, TrainingProgress

__all__ = [
    "ACTION_KEYS",
    "BaseDetectiveAI",
    "BaselineDetectiveAI",
    "DifficultyProfile",
    "ExpectimaxDetectiveAI",
    "ExpectiminimaxDetectiveAI",
    "ImprovedDetectiveAI",
    "InvestigationSearchPlanner",
    "LearningMemory",
    "MinimaxDetectiveAI",
    "PlannedAction",
    "SearchResult",
    "SelfPlayTrainer",
    "SuspectAI",
    "SuspectReply",
    "TrainingProgress",
    "encode_observation_state",
    "get_difficulty_profile",
    "load_learning_memory",
    "reset_learning_memory",
    "save_learning_memory",
]
