# Changelog

## [2.0.0] - 2026-12-10
### Added
- Persistent Tabular Q-Learning + Experience Replay (`mindheist/ai/learning.py`) stored atomically in `data/ai_memory.json` with corrupted-file recovery.
- Fair Self-Play Trainer (`mindheist/ai/trainer.py`) using separate training seeds (`10000+`) and post-episode reward calculation.
- Procedural Case Generator (`mindheist/case_generator.py`) with 15-suspect pool, 4 crime templates, seed reproducibility, and structural anti-repetition (`data/case_history.json`).
- Strategic Suspect AI (`mindheist/ai/suspect_ai.py`) with 10 behavioral strategies.
- Default Suspicion Privacy + `REVEAL AI ANALYSIS` toggle and warning gate (`mindheist/ui/screens_play.py`).
- Grounded, learning-informed AI explanations distinguishing `[Fact]`, `[Contradiction]`, `[Suspicion]`, `[Inference]`, and `[Uncertainty]`.
- AI Training & Learning Center screen (`training_center`) with non-blocking batch training and confirmation-gated reset.
- Expanded `pytest` suite to 15 tests and added held-out learning progression evaluation.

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
