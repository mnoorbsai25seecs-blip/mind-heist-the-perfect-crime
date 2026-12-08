# Team Contributions — Mind Heist – The Perfect Crime

**Course:** CS272 – Artificial Intelligence  
**Institution:** National University of Sciences and Technology (NUST), SEECS – Department of Computing  
**Semester:** Fall 2026 | **Section:** BSAI-22K25  

> **Note:** The work packages below document the balanced, role-based division of project responsibilities assigned across the three team members. Actual software implementation and integration were executed systematically across these modules.

## 1. Muhammad Asad Nor (CMS 542036) — Case Design and Evidence Systems
- **Case Design & Scenario Data:** Designed the 5 distinct crime scenarios (`data/cases/*.json`), ensuring varied settings, motives, timelines, and red herrings.
- **Hidden-Truth & Evidence Representation:** Modeled `CaseTruth`, `Evidence`, `Location`, and `PublicCaseInfo` in `mindheist/models.py` and `mindheist/case_loader.py`.
- **Evidence Discovery & Examination:** Implemented location search, clue discovery, and forensic examination mechanics.
- **Evidence-Assessment AI Contribution:** Calibrated evidence `reliability`, `relevance_weight`, and red-herring discounting rules.
- **Interface:** Case briefing, location investigation, evidence detail, and evidence board screens.
- **Testing & Documentation:** Case validation tests, evidence consistency checks, and scenario documentation.

## 2. Moaz Abdul Momin (CMS 546018) — Suspect and Interrogation Systems
- **Suspect Profiles & Relationships:** Modeled the 5 suspects per case with distinct personalities, motives, alibis, and inter-suspect relationships.
- **Suspect Knowledge & Secrets:** Separated crime-related secrets from unrelated personal secrets (`SuspectPrivateState`).
- **Interrogation & Response Systems:** Implemented `SuspectAI` (`mindheist/ai/suspect_ai.py`) with non-repetitive, adaptive responses across *Friendly*, *Press*, and *Confront* styles.
- **Suspect Reasoning AI Contribution:** Designed pressure thresholds, deflection probabilities, and Mode 2 suspect response strategies.
- **Interface:** Suspect overview and interrogation screens (both Detective and Suspect modes).
- **Testing & Documentation:** Interrogation adaptation tests, knowledge-boundary tests, and suspect behavior documentation.

## 3. Jalilurehman Saeed (CMS 578322) — Detective Decisions and Evaluation
- **Investigation Progression & Action Management:** Built `InvestigationEngine` (`mindheist/engine/investigation_engine.py`) and turn/action legality rules across all 3 modes.
- **Final Accusation & Terminal Outcomes:** Implemented accusation resolution, inconclusive handling, and Mode 3 rival comparison.
- **Baseline Detective Strategy:** Implemented `BaselineDetectiveAI` (`mindheist/ai/baseline_ai.py`).
- **Improved Detective Integration:** Implemented `ImprovedDetectiveAI` (`mindheist/ai/improved_ai.py`) with Bayesian log-likelihood updates and information-gain action selection.
- **Interface:** Investigation log, AI reasoning summary, final accusation, and results screens.
- **Evaluation & Documentation:** Built `evaluation/evaluator.py`, ran comparative experiments, and documented failure analysis.

## Shared Responsibilities
- System architecture and strict public-vs-truth boundary design.
- Integration, cross-testing, and bug resolution.
- Documentation (`README.md`, `PROJECT_REPORT.md`, `TEAM_CONTRIBUTIONS.md`, `CHANGELOG.md`).
- Presentation and viva preparation.
