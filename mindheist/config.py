"""Portable configuration and visual theme constants for Mind Heist."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

# Portable relative paths resolved from package root
PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent
DATA_DIR = ROOT_DIR / "data"
CASES_DIR = DATA_DIR / "cases"
AI_MEMORY_FILE = DATA_DIR / "ai_memory.json"
CASE_HISTORY_FILE = DATA_DIR / "case_history.json"
SAVES_DIR = ROOT_DIR / "saves"
SETTINGS_FILE = SAVES_DIR / "settings.json"

APP_TITLE = "Mind Heist – The Perfect Crime"
APP_SUBTITLE = "CS272 Artificial Intelligence Investigation Game"
VERSION = "1.0.0"

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 760
FPS = 60


class GameMode(str, Enum):
    DETECTIVE = "detective"
    SUSPECT = "suspect"
    RIVAL = "rival"
    AI_VS_AI = "ai_vs_ai"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class AIAgentType(str, Enum):
    BASELINE = "baseline"
    IMPROVED = "improved"
    MINIMAX = "minimax"
    EXPECTIMAX = "expectimax"
    EXPECTIMINIMAX = "expectiminimax"


class SearchStrategy(str, Enum):
    ASTAR = "astar"
    GREEDY = "greedy"
    UCS = "ucs"
    BFS = "bfs"
    DFS = "dfs"


AI_MODEL_LABELS: dict[AIAgentType, str] = {
    AIAgentType.IMPROVED: "Bayesian + Q-Learning",
    AIAgentType.MINIMAX: "Minimax (Alpha-Beta)",
    AIAgentType.EXPECTIMAX: "Expectimax",
    AIAgentType.EXPECTIMINIMAX: "Expectiminimax",
    AIAgentType.BASELINE: "Baseline Rule-Based",
}

SEARCH_STRATEGY_LABELS: dict[SearchStrategy, str] = {
    SearchStrategy.ASTAR: "A* Search (f=g+h)",
    SearchStrategy.GREEDY: "Greedy Best-First (h)",
    SearchStrategy.UCS: "Uniform Cost (UCS)",
    SearchStrategy.BFS: "Breadth-First (BFS)",
    SearchStrategy.DFS: "Depth-First (DFS)",
}


class QuestionStyle(str, Enum):
    FRIENDLY = "friendly"
    PRESS = "press"
    CONFRONT = "confront"


class SuspectResponseType(str, Enum):
    TRUTH = "truth"
    EVASIVE = "evasive"
    CONCEAL_SECRET = "conceal_secret"
    EXPLAIN_EVIDENCE = "explain_evidence"
    CHALLENGE = "challenge"


# Visual Theme: Dark Navy & Charcoal with Subtle Gold & Muted Red
PALETTE = {
    "bg_navy": (13, 19, 33),         # #0D1321
    "bg_charcoal": (24, 33, 52),     # #182134
    "panel": (30, 41, 64),           # #1E2940
    "panel_alt": (38, 51, 78),       # #26334E
    "border": (60, 76, 110),         # #3C4C6E
    "gold": (212, 175, 55),          # #D4AF37
    "gold_dim": (163, 134, 44),      # #A3862C
    "red_muted": (200, 75, 75),      # #C84B4B
    "green_muted": (74, 168, 120),   # #4AA878
    "blue_accent": (88, 152, 224),   # #5898E0
    "text_primary": (236, 240, 248), # #ECF0F8
    "text_muted": (160, 174, 196),   # #A0AEC4
    "text_dark": (18, 24, 38),       # #121826
}

DEFAULT_SETTINGS = {
    "ai_agent": AIAgentType.IMPROVED.value,
    "search_strategy": SearchStrategy.ASTAR.value,
    "ai2_agent": AIAgentType.BASELINE.value,
    "ai2_search": SearchStrategy.BFS.value,
    "show_ai_hints": True,
    "compact_log": False,
    "sound_effects": True,
}
