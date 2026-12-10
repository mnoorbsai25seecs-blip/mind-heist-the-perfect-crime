# Mind Heist – The Perfect Crime

**Course:** CS272 – Artificial Intelligence  
**University:** National University of Sciences and Technology (NUST), SEECS – Department of Computing  
**Semester:** Fall 2026 | **Section:** BSAI-22K25  

## Team Members
1. **Muhammad Asad Nor** — CMS 542036 (Case Design and Evidence Systems)
2. **Moaz Abdul Momin** — CMS 546018 (Suspect and Interrogation Systems)
3. **Jalilurehman Saeed** — CMS 578322 (Detective Decisions and Evaluation)

## Key AI & Gameplay Features (v2.0 Upgrade)
- **Persistent Reinforcement Learning (`mindheist/ai/learning.py`, `trainer.py`):** Tabular Q-learning with experience replay trained via fair self-play simulation (`120` episodes completed, `95.45%` training accuracy). Learned Q-values and strategy stats persist in `./data/ai_memory.json` with atomic writes and corrupted-file recovery.
- **Hidden AI Suspicions by Default:** AI suspicion percentages, rankings, and internal reasoning are hidden during normal gameplay. Players can deliberately click **`REVEAL AI ANALYSIS`** (with a clear spoiler warning) and hide it again at any time.
- **Procedural Case Generation & Anti-Repetition (`mindheist/case_generator.py`):** Generates seed-reproducible cases from 4 crime templates and a 15-suspect pool, with structural fingerprinting in `./data/case_history.json` to avoid repeating recent combinations.
- **Strategic AI Suspects (`mindheist/ai/suspect_ai.py`):** 10 distinct behavioral strategies (*cooperative*, *defensive*, *evasive*, *manipulative*, *nervous*, *overconfident*, *protective*, *secretive*, *truthful_suspicious*, *deceptive_confronted*) adapting to questioning style, evidence, and guilt/secrets.
- **AI Training & Learning Center:** Built-in UI screen (`training_center`) with non-blocking batch training, Start/Pause/Resume/Stop controls, difficulty stats, and confirmation-gated memory reset.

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
