# Mind Heist – The Perfect Crime

**Course:** CS272 – Artificial Intelligence  
**University:** National University of Sciences and Technology (NUST), SEECS – Department of Computing  
**Semester:** Fall 2026 | **Section:** BSAI-22K25  

## Team Members
1. **Muhammad Asad Nor** — CMS 542036 (Case Design and Evidence Systems)
2. **Moaz Abdul Momin** — CMS 546018 (Suspect and Interrogation Systems)
3. **Jalilurehman Saeed** — CMS 578322 (Detective Decisions and Evaluation)

## Overview
*Mind Heist – The Perfect Crime* is a portable, offline-capable 2D detective investigation game built in Python and Pygame (`pygame-ce`). It features **3 Player-vs-AI gameplay modes**, **5 distinct data-driven crime cases** (each with 5 suspects and 1 culprit), **3 AI difficulty levels**, and a comparative evaluation of a **Baseline Rule-Based AI** against an **Improved Bayesian Information-Gain AI**.

## Gameplay Modes
1. **Mode 1 — The Detective**: Investigate locations, examine clues, interrogate AI suspects using *Friendly*, *Press*, and *Confront* tactics, present evidence to expose contradictions, and make the final accusation.
2. **Mode 2 — The Suspect**: Play as one of the 5 suspects (guilty or innocent) while an AI Detective investigates the crime and questions you. Choose whether to tell the truth, evade, conceal personal secrets, explain suspicious evidence, or challenge accusations.
3. **Mode 3 — The Rival Investigation**: Compete turn-by-turn against a Rival AI Detective on the same public case. Both sides share equal legal actions and have zero access to hidden ground truth.

## Five Cases (Playable in All 3 Modes)
1. *The Velvet Vault* — Heritage Museum Gala (Islamabad)
2. *Silent Signal* — Apex Robotics Cleanroom (Lahore)
3. *Midnight Express* — Karakorum Night Sleeper Train
4. *The Phantom Ledger* — Crescent Meridian Bank HQ (Karachi)
5. *Ashes of the Observatory* — Margalla Ridge Observatory (Islamabad)

## Installation & Launch (Windows)

### On This PC
Double-click `run_game.bat` or run:
```powershell
cd C:\MindHeist
.\.venv\Scripts\python.exe main.py
```

### On Another Windows PC
1. Install **Python 3.10+** (with *Add Python to PATH* checked).
2. Copy or clone the repository folder.
3. Double-click `setup.bat` (creates `.venv` and installs `requirements.txt`).
4. Double-click `run_game.bat` to play!

## Testing & Evaluation
- Run automated tests: `run_tests.bat` (or `python -m pytest -v`)
- Run AI benchmark: `run_evaluation.bat` (or `python -m evaluation.evaluator`)

## Project Structure
- `main.py` — Application entry point
- `mindheist/config.py` — Portable relative paths, enums, and dark-navy/gold theme palette
- `mindheist/models.py` — Domain dataclasses with strict separation between `PublicCaseInfo` and `CaseTruth`
- `mindheist/case_loader.py` — JSON case loader and schema validator
- `mindheist/ai/` — `DifficultyProfile`, `BaselineDetectiveAI`, `ImprovedDetectiveAI`, `SuspectAI`
- `mindheist/engine/` — Pure-Python `InvestigationEngine` and JSON `save_manager`
- `mindheist/ui/` — Pygame `MindHeistApp`, reusable widgets, and all 17 screens
- `data/cases/` — 5 JSON case definitions
- `evaluation/` — Repeatable AI benchmark (`evaluator.py`, `results.json`)
- `tests/` — `pytest` suite (`test_mindheist.py`)
