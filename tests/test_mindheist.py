"""Automated test suite for Mind Heist – The Perfect Crime."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mindheist.ai import BaselineDetectiveAI, ImprovedDetectiveAI
from mindheist.case_loader import load_all_cases
from mindheist.config import (
    AIAgentType,
    CASES_DIR,
    Difficulty,
    GameMode,
    QuestionStyle,
    ROOT_DIR,
    SuspectResponseType,
)
from mindheist.engine import (
    InvestigationEngine,
    load_session_snapshot,
    save_session_snapshot,
)
from mindheist.models import DetectiveObservation


@pytest.fixture(scope="module")
def all_cases():
    return load_all_cases()


def test_portable_relative_paths():
    assert ROOT_DIR.is_dir()
    assert CASES_DIR.is_dir()
    assert not str(CASES_DIR.relative_to(ROOT_DIR)).startswith("C:")


def test_five_cases_loaded_and_valid(all_cases):
    assert len(all_cases) >= 5
    for bundle in all_cases:
        assert len(bundle.public.suspects) == 5
        culprits = [s for s in bundle.truth.suspect_privates.values() if s.is_culprit]
        assert len(culprits) == 1
        assert culprits[0].suspect_id == bundle.truth.culprit_id
        # Verify all location evidence IDs exist
        for loc in bundle.public.locations:
            assert len(loc.evidence_ids) >= 1
            for eid in loc.evidence_ids:
                assert eid in bundle.public.evidence_catalog


def test_ai_information_boundary(all_cases):
    bundle = all_cases[0]
    obs = DetectiveObservation(case=bundle.public, turn=0, max_turns=16)
    assert not hasattr(obs, "culprit_id")
    assert not hasattr(obs.case, "culprit_id")
    for s in obs.case.suspects:
        assert not hasattr(s, "is_culprit")
        assert not hasattr(s, "secret")


def test_evidence_discovery_examination_and_legality(all_cases):
    bundle = all_cases[0]
    eng = InvestigationEngine(bundle, GameMode.DETECTIVE, Difficulty.MEDIUM, seed=10)
    with pytest.raises(ValueError):
        eng.player_examine_evidence(next(iter(bundle.public.evidence_catalog)))

    first_loc = bundle.public.locations[0]
    eng.player_search_location(first_loc.id)
    for eid in first_loc.evidence_ids:
        assert eid in eng.player_obs.discovered_evidence
    eng.player_examine_evidence(first_loc.evidence_ids[0])
    assert first_loc.evidence_ids[0] in eng.player_obs.examined_evidence


def test_interrogation_adaptation_and_contradiction(all_cases):
    bundle = all_cases[0]
    eng = InvestigationEngine(bundle, GameMode.DETECTIVE, Difficulty.HARD, seed=7)
    culprit_id = bundle.truth.culprit_id

    r1 = eng.player_interrogate(culprit_id, QuestionStyle.PRESS)
    r2 = eng.player_interrogate(culprit_id, QuestionStyle.PRESS)
    assert r1 != r2  # Non-repetitive adaptive responses

    # Discover all evidence and present contradicting evidence
    for loc in bundle.public.locations:
        eng.player_search_location(loc.id)
    for eid, ev in bundle.public.evidence_catalog.items():
        if ev.contradicts_claim_ids and culprit_id in ev.implicated_suspect_ids:
            eng.player_present_evidence(culprit_id, eid)
            break
    assert any(c.suspect_id == culprit_id for c in eng.player_obs.contradictions)


def test_ai_belief_updates_and_difficulty_differences(all_cases):
    bundle = all_cases[0]
    obs = DetectiveObservation(case=bundle.public, turn=3, max_turns=16)
    base = BaselineDetectiveAI(Difficulty.MEDIUM, seed=1)
    imp = ImprovedDetectiveAI(Difficulty.HARD, seed=1)

    b0 = imp.evaluate_beliefs(obs)
    assert pytest.approx(sum(b0.suspicion.values()), abs=1e-2) == 1.0

    # Add examined high-reliability culprit evidence
    for eid, ev in bundle.public.evidence_catalog.items():
        if bundle.truth.culprit_id in ev.implicated_suspect_ids and not ev.is_red_herring:
            obs.discovered_evidence.add(eid)
            obs.examined_evidence.add(eid)

    b1 = imp.evaluate_beliefs(obs)
    assert b1.top_suspect_id == bundle.truth.culprit_id
    assert b1.confidence > b0.confidence
    assert base.evaluate_beliefs(obs).top_suspect_id is not None


def test_all_three_modes_and_five_cases_playable(all_cases):
    for bundle in all_cases:
        # Mode 1: Detective
        e1 = InvestigationEngine(bundle, GameMode.DETECTIVE, Difficulty.MEDIUM, seed=42)
        e1.player_search_location(bundle.public.locations[0].id)
        res1 = e1.player_accuse(bundle.truth.culprit_id)
        assert res1.outcome == "correct"
        assert e1.winner == "player"

        # Mode 2: Suspect (play through until terminal verdict)
        e2 = InvestigationEngine(bundle, GameMode.SUSPECT, Difficulty.EASY, seed=42)
        steps = 0
        while not e2.finished and steps < 25:
            if e2.pending_suspect_prompt:
                opts = e2.pending_suspect_prompt.available_responses
                e2.submit_suspect_response(opts[0][0])
            steps += 1
        assert e2.finished
        assert e2.winner in ("player", "ai")

        # Mode 3: Rival Investigation
        e3 = InvestigationEngine(bundle, GameMode.RIVAL, Difficulty.HARD, seed=42)
        e3.player_search_location(bundle.public.locations[0].id)
        assert e3.rival_obs.turn >= 1
        res3 = e3.player_accuse(bundle.truth.culprit_id)
        assert res3.outcome == "correct"


def test_all_three_difficulties_in_mode_2(all_cases):
    bundle = all_cases[1]
    for diff in (Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD):
        eng = InvestigationEngine(bundle, GameMode.SUSPECT, diff, seed=99)
        assert eng.difficulty == diff
        if eng.pending_suspect_prompt:
            msg = eng.submit_suspect_response(SuspectResponseType.EVASIVE)
            assert isinstance(msg, str) and len(msg) > 0


def test_save_and_load_roundtrip(all_cases, tmp_path: Path):
    bundle = all_cases[0]
    eng = InvestigationEngine(bundle, GameMode.DETECTIVE, Difficulty.MEDIUM, seed=5)
    eng.player_search_location(bundle.public.locations[0].id)
    saved = save_session_snapshot(eng.to_snapshot(), slot_name="test_slot.json", saves_dir=tmp_path)
    assert saved.exists()
    loaded = load_session_snapshot(slot_name="test_slot.json", saves_dir=tmp_path)
    assert loaded is not None
    assert loaded["case_id"] == bundle.public.case_id
    assert loaded["player_obs"]["turn"] == 1


def test_evaluation_reproducibility():
    from evaluation.evaluator import run_benchmark

    r1 = run_benchmark(seeds=(10, 11))
    r2 = run_benchmark(seeds=(10, 11))
    assert set(r1["summary"].keys()) == set(r2["summary"].keys())
    for k in r1["summary"]:
        for metric in ("runs", "correct_rate", "false_accusation_rate", "inconclusive_rate", "avg_actions"):
            assert r1["summary"][k][metric] == r2["summary"][k][metric]
        assert r1["summary"][k]["avg_time_ms"] >= 0.0


def test_all_18_pygame_screens_render_headless():
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    from mindheist.ui.app import MindHeistApp, SCREEN_RENDERERS

    app = MindHeistApp(headless=True)
    app.start_new_investigation()
    assert len(SCREEN_RENDERERS) == 18
    assert app.engine is not None
    assert app.engine.ai_analysis_revealed is False  # Hidden by default!
    for screen_name in SCREEN_RENDERERS:
        if screen_name == "results" and app.engine:
            app.engine.player_accuse(app.engine.bundle.truth.culprit_id)
        app.navigate(screen_name)
        app.render_frame((100, 100))

    # Test reveal and hide toggle
    app.toggle_ai_analysis()
    assert app.engine.ai_analysis_revealed is True
    app.navigate("ai_reasoning")
    app.render_frame((100, 100))
    app.toggle_ai_analysis()
    assert app.engine.ai_analysis_revealed is False

    import pygame
    pygame.quit()


def test_persistent_learning_and_corrupted_recovery(tmp_path: Path):
    from mindheist.ai.learning import (
        LearningMemory,
        load_learning_memory,
        reset_learning_memory,
        save_learning_memory,
    )
    from mindheist.ai.trainer import SelfPlayTrainer

    mem_path = tmp_path / "ai_memory.json"
    mem = LearningMemory()
    trainer = SelfPlayTrainer(memory=mem, base_seed=15000)
    res = trainer.run_single_episode(difficulty=Difficulty.HARD, seed=15001)
    assert res["outcome"] in ("correct", "false_accusation", "inconclusive")
    assert mem.total_episodes == 1
    assert len(mem.q_table) >= 1

    save_learning_memory(mem, mem_path)
    loaded = load_learning_memory(mem_path)
    assert loaded.loaded_from_disk is True
    assert loaded.total_episodes == 1
    assert loaded.q_table == mem.q_table

    # Corrupted file recovery
    mem_path.write_text("{corrupted json", encoding="utf-8")
    recovered = load_learning_memory(mem_path)
    assert recovered.corrupted_recovered is True
    assert recovered.total_episodes == 0

    # Reset
    reset_mem = reset_learning_memory(mem_path)
    assert reset_mem.total_episodes == 0


def test_difficulty_learning_separation(all_cases):
    from mindheist.ai.learning import LearningMemory

    mem = LearningMemory(total_episodes=40)
    easy_ai = ImprovedDetectiveAI(Difficulty.EASY, seed=1, memory=mem)
    med_ai = ImprovedDetectiveAI(Difficulty.MEDIUM, seed=1, memory=mem)
    hard_ai = ImprovedDetectiveAI(Difficulty.HARD, seed=1, memory=mem)
    assert easy_ai._q_blend_weight() < med_ai._q_blend_weight() < hard_ai._q_blend_weight()


def test_procedural_case_generation_consistency_and_antirepeat(tmp_path: Path):
    from mindheist.case_generator import compute_case_fingerprint, generate_case

    hist_path = tmp_path / "case_history.json"
    b1, s1 = generate_case(seed=3000, avoid_repetition=True, history_path=hist_path)
    b1_repro, _ = generate_case(seed=s1, avoid_repetition=False)
    assert b1.public.title == b1_repro.public.title
    assert b1.truth.culprit_id == b1_repro.truth.culprit_id

    fps = {compute_case_fingerprint(b1)}
    for i in range(1, 6):
        bi, _ = generate_case(seed=3000 + i, avoid_repetition=True, history_path=hist_path)
        assert len(bi.public.suspects) == 5
        assert len({s.name for s in bi.public.suspects}) == 5
        assert len([s for s in bi.truth.suspect_privates.values() if s.is_culprit]) == 1
        fps.add(compute_case_fingerprint(bi))
        # Verify playable in Mode 1
        eng = InvestigationEngine(bi, GameMode.DETECTIVE, Difficulty.MEDIUM, seed=i)
        res = eng.player_accuse(bi.truth.culprit_id)
        assert res.outcome == "correct"
    assert len(fps) >= 4  # Anti-repetition ensures diverse cases


def test_suspect_strategies_and_grounded_explanations(all_cases):
    from mindheist.ai.learning import LearningMemory
    from mindheist.ai.suspect_ai import SuspectAI

    bundle = all_cases[0]
    sai = SuspectAI(Difficulty.HARD, seed=5)
    strategies = {
        sai.infer_strategy(s, bundle.truth.suspect_privates[s.id])
        for s in bundle.public.suspects
    }
    assert len(strategies) >= 3  # Diverse strategies across the 5 suspects

    # Grounded explanations distinguish facts, suspicions, and learned policy
    mem = LearningMemory(total_episodes=25)
    mem.record_episode_outcome(Difficulty.HARD, "correct", 6, ["examine_best"])
    ai = ImprovedDetectiveAI(Difficulty.HARD, seed=5, memory=mem)
    obs = DetectiveObservation(case=bundle.public, turn=2, max_turns=16)
    first_eid = next(iter(bundle.public.evidence_catalog))
    obs.discovered_evidence.add(first_eid)
    obs.examined_evidence.add(first_eid)
    beliefs = ai.evaluate_beliefs(obs)
    assert any(tag in beliefs.last_decision_summary for tag in ("[Inference]", "Learned policy"))
    assert any(tag in step for step in beliefs.reasoning_steps for tag in ("[Fact]", "[Inference]", "[Contradiction]", "[Uncertainty]"))
