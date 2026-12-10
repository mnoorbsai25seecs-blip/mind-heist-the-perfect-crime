# Mind Heist – The Perfect Crime: Technical & AI Project Report

**Course:** CS272 – Artificial Intelligence  
**University:** National University of Sciences and Technology (NUST)  
**Department:** SEECS – Department of Computing  
**Semester:** Fall 2026 | **Section:** BSAI-22K25  
**Team Members:**
1. Muhammad Asad Nor — CMS 542036
2. Moaz Abdul Momin — CMS 546018
3. Jalilurehman Saeed — CMS 578322

---

## 1. Project Overview
*Mind Heist – The Perfect Crime* is a 2D detective investigation game built in Python and Pygame (`pygame-ce`) designed to run portably and offline on Windows machines with modest hardware (tested on 4 GB RAM). Every case features five suspects—each with distinct personalities, motives, relationships, and personal secrets—and exactly one culprit.

## 2. State Representation & Information Boundaries
A core design requirement is strict separation between hidden ground truth and observable detective state:
- `PublicCaseInfo` & `DetectiveObservation` (`mindheist/models.py`): Contains only the crime summary, suspect public profiles, locations, discovered/examined evidence, revealed claims, and detected contradictions.
- `CaseTruth` & `SuspectPrivateState`: Stores `culprit_id`, true timeline, and hidden secrets. **Never** passed to `BaselineDetectiveAI` or `ImprovedDetectiveAI` (verified by `test_ai_information_boundary`).

## 3. Gameplay Modes & Available Actions
1. **Mode 1 — The Detective:** Player searches locations, examines evidence, interrogates AI suspects (*Friendly*, *Press*, *Confront*), presents evidence to expose contradictions, reviews AI reasoning, and makes a final accusation (or declares inconclusive).
2. **Mode 2 — The Suspect:** Player assumes one of the 5 suspect identities (guilty or innocent). The AI Detective investigates the case and questions the player, who responds with *Truth*, *Evasive*, *Conceal Secret*, *Explain Evidence*, or *Challenge*.
3. **Mode 3 — The Rival Investigation:** Player and Rival AI Detective investigate the same case turn-by-turn with equal legal actions and public progress awareness.

## 4. AI Strategies & Difficulty Levels
- **Baseline AI (`BaselineDetectiveAI`):** Additive equal-weight scoring over implicated/exonerated suspects and contradictions, sequential location search, and no reliability or red-herring filtering.
- **Improved AI (`ImprovedDetectiveAI`):**
  - Maintains a normalized Bayesian posterior $P(\text{culprit}=s \mid \text{observations})$ via log-likelihood updates weighted by `evidence.reliability * evidence.relevance_weight`.
  - Discounts red herrings (`is_red_herring` or low relevance) after examination and distinguishes unrelated personal secrets from forensic proof.
  - Prioritizes actions by expected information gain (highest-value unexamined evidence, contradicting evidence presentations, high-uncertainty locations).
  - Enforces a premature-accusation guard requiring posterior confidence, minimum examined clues, and core contradictions (returning `INCONCLUSIVE` if proof remains insufficient).
- **Difficulty Levels (Easy, Medium, Hard):** Adjusts `observation_noise`, `overlook_evidence_prob`, `reliability_weighting`, `contradiction_weight`, `accuse_threshold`, `allow_inconclusive`, and suspect `evasion_skill` / `deflect_prob`.

## 5. Evaluation Methodology & Actual Results
Experiments were executed via `python -m evaluation.evaluator` across all **5 cases × 3 difficulties × 5 seeds (101, 202, 303, 404, 505) = 25 runs per configuration** (150 runs per regime) under two budgets:

### A. Full Investigation Budget (`max_turns=16`, Peak Memory: `70.31 KB`)
| Agent / Difficulty | Correct Rate | False Accusation | Inconclusive | Avg Actions | Avg Time (ms) |
|---|---:|---:|---:|---:|---:|
| `baseline_easy` | 100.0% | 0.0% | 0.0% | 2.00 | 0.787 |
| `baseline_medium` | 100.0% | 0.0% | 0.0% | 3.72 | 1.549 |
| `baseline_hard` | 100.0% | 0.0% | 0.0% | 10.20 | 5.057 |
| `improved_easy` | 100.0% | 0.0% | 0.0% | 3.96 | 12.186 |
| `improved_medium` | 100.0% | 0.0% | 0.0% | 8.88 | 25.145 |
| `improved_hard` | 100.0% | 0.0% | 0.0% | 9.44 | 20.481 |

### B. Constrained Budget (`max_turns=5`, Peak Memory: `66.72 KB`)
| Agent / Difficulty | Correct Rate | False Accusation | Inconclusive | Avg Actions | Avg Time (ms) |
|---|---:|---:|---:|---:|---:|
| `baseline_easy` | 100.0% | 0.0% | 0.0% | 2.00 | 2.185 |
| `baseline_medium` | 100.0% | 0.0% | 0.0% | 2.80 | 3.198 |
| `baseline_hard` | **60.0%** | 0.0% | **40.0%** | 4.20 | 3.760 |
| `improved_easy` | 100.0% | 0.0% | 0.0% | 3.96 | 6.719 |
| `improved_medium` | 100.0% | 0.0% | 0.0% | 5.00 | 8.744 |
| `improved_hard` | **100.0%** | 0.0% | 0.0% | 5.00 | 9.370 |

## 6. Failure Analysis & Limitations
- **Why `baseline_hard` dropped to 60.0% under `max_turns=5`:** Baseline AI searches locations in fixed sequential order without information-gain targeting, running out of turns before accumulating enough unweighted evidence to pass the Hard threshold (`0.70`), resulting in 40.0% inconclusive outcomes. `ImprovedDetectiveAI` targets high-value evidence and technical locations first, achieving 100.0% accuracy in 5.00 actions.
- **Limitations:**
  1. Suspect dialogue uses structured claim templates rather than free-form natural language generation (intentional for offline 4 GB RAM portability).
  2. Evidence is static per case JSON rather than procedurally randomized across locations.
  3. Audio chimes are optional UI feedback only (no bundled `.wav` assets to keep repository lightweight).

## 8. Persistent AI Learning, Self-Play, and Suspicion Privacy (v2.0 Upgrade)
- **Learning Method:** Lightweight **Tabular Q-Learning + Experience Replay (`deque(maxlen=250)`)** in `mindheist/ai/learning.py` and `mindheist/ai/trainer.py`. States encode `(phase, unexamined_clues, contradiction_bucket, confidence_bucket, evasion_bucket)` strictly from `DetectiveObservation` (zero hidden truth access). Rewards are computed only after each episode terminates (`+12.0` corroborated win, `+4.0` uncorroborated win, `-15.0` false accusation).
- **Persistent Memory:** Stored atomically in `data/ai_memory.json` (separate from user saves in `saves/`), with automatic fallback recovery if missing or corrupted. Currently persisted: **120 self-play episodes** (`95.45%` training accuracy).
- **Difficulty Separation:** Easy blends `15%` learned Q-values, Medium blends `60%`, and Hard uses `100%` learned Q-values + full reliability weighting.
- **Procedural Case Generation & Anti-Repetition:** `mindheist/case_generator.py` samples 5 unique suspects from a 15-archetype pool across 4 crime templates, derives consistent timelines/evidence/contradictions, and tracks structural fingerprints in `data/case_history.json` to prevent repetition.
- **Suspicion Privacy:** `InvestigationEngine.ai_analysis_revealed` defaults to `False` on every new game. Ordinary gameplay screens hide AI suspicion percentages and rankings until the player explicitly clicks **`REVEAL AI ANALYSIS`**.
- **Learning Progression Results (Held-out Procedural Cases, `max_turns=5`, Hard):**
  - `untrained_0ep` (0 episodes): `100.0%` correct, `0.0%` false acc, `5.00` avg actions
  - `partial_15ep` (15 episodes): `100.0%` correct, `0.0%` false acc, `5.00` avg actions
  - `experienced_60ep` (60 episodes): `100.0%` correct, `0.0%` false acc, `5.00` avg actions
  *(Note: Because the underlying Bayesian info-gain heuristic already achieves 100% on 5-turn held-out procedural cases, accuracy is at ceiling; Q-learning additionally reinforces corroboration discipline and adapts interrogation priorities from player behavior.)*
