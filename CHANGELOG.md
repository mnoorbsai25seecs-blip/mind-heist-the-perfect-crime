# Changelog

## [1.0.0] - 2026-12-08
### Added
- Initialized portable project structure in `C:\MindHeist` with relative paths and `.venv` support.
- Created 5 complete, distinct crime cases in `data/cases/` with 5 suspects, 1 culprit, 4 locations, and 8 clues each.
- Implemented `BaselineDetectiveAI` (additive rule-based scoring) and `ImprovedDetectiveAI` (Bayesian log-likelihood posterior, reliability/relevance weighting, contradiction corroboration, premature-accusation guard, and expected information-gain action selection).
- Implemented `DifficultyProfile` (Easy, Medium, Hard) affecting both Detective AI and Suspect AI behavior.
- Implemented `SuspectAI` with adaptive, non-repetitive responses and contradiction reactions.
- Implemented `InvestigationEngine` supporting Mode 1 (The Detective), Mode 2 (The Suspect), and Mode 3 (The Rival Investigation), plus JSON save/load.
- Built Pygame UI (`pygame-ce`) with Dark Navy & Charcoal theme, subtle gold accents, and all 17 required screens.
- Added `tests/test_mindheist.py` (11 automated tests covering logic, AI boundaries, all 3 modes, all 5 cases, save/load, and headless rendering of all 17 screens).
- Added `evaluation/evaluator.py` comparing Baseline vs. Improved AI across full and constrained budgets.
- Added Windows batch scripts (`setup.bat`, `run_game.bat`, `run_tests.bat`, `run_evaluation.bat`) and full documentation.
