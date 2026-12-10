"""Repeatable evaluation comparing Baseline AI vs. Improved AI across cases and difficulties."""

from __future__ import annotations

import json
from pathlib import Path
import time
import tracemalloc
from typing import Any

from mindheist.ai import BaselineDetectiveAI, ImprovedDetectiveAI
from mindheist.ai.learning import LearningMemory
from mindheist.ai.trainer import SelfPlayTrainer
from mindheist.case_generator import generate_case
from mindheist.case_loader import load_all_cases
from mindheist.config import AIAgentType, Difficulty, GameMode, ROOT_DIR
from mindheist.engine.investigation_engine import InvestigationEngine


def simulate_single_run(
    bundle,
    agent_type: AIAgentType,
    difficulty: Difficulty,
    seed: int,
    max_turns: int = 16,
) -> dict[str, Any]:
    """Run one headless investigation with the specified Detective AI."""
    eng = InvestigationEngine(
        bundle=bundle,
        mode=GameMode.DETECTIVE,
        difficulty=difficulty,
        agent_type=agent_type,
        seed=seed,
        max_turns=max_turns,
    )
    ai = (
        BaselineDetectiveAI(difficulty=difficulty, seed=seed)
        if agent_type == AIAgentType.BASELINE
        else ImprovedDetectiveAI(difficulty=difficulty, seed=seed)
    )

    t0 = time.perf_counter()
    while not eng.finished and eng.player_obs.turn < max_turns:
        action = ai.choose_action(eng.player_obs)
        if action.action_type == "search_location" and action.target_id:
            eng.player_search_location(action.target_id)
        elif action.action_type == "examine_evidence" and action.target_id:
            eng.player_examine_evidence(action.target_id)
        elif action.action_type == "interrogate" and action.target_id:
            from mindheist.config import QuestionStyle
            style = QuestionStyle(action.secondary_id) if action.secondary_id else QuestionStyle.PRESS
            eng.player_interrogate(action.target_id, style)
        elif action.action_type == "present_evidence" and action.target_id and action.secondary_id:
            eng.player_present_evidence(action.target_id, action.secondary_id)
        elif action.action_type == "inconclusive":
            eng.player_accuse(None)
            break
        elif action.action_type == "accuse":
            eng.player_accuse(action.target_id)
            break

    if not eng.finished:
        beliefs = ai.evaluate_beliefs(eng.player_obs)
        if ai.profile.allow_inconclusive and beliefs.confidence < ai.profile.accuse_threshold - 0.1:
            eng.player_accuse(None)
        else:
            eng.player_accuse(beliefs.top_suspect_id)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert eng.player_result is not None
    return {
        "case_id": bundle.public.case_id,
        "agent": agent_type.value,
        "difficulty": difficulty.value,
        "seed": seed,
        "outcome": eng.player_result.outcome,
        "actions": eng.player_result.actions_taken,
        "decision_time_ms": elapsed_ms,
    }


def run_benchmark(seeds: tuple[int, ...] = (101, 202, 303, 404, 505), max_turns: int = 16) -> dict[str, Any]:
    """Run full benchmark across all 5 cases, 3 difficulties, and both AI agents."""
    cases = load_all_cases()
    records: list[dict[str, Any]] = []

    tracemalloc.start()
    for agent_type in (AIAgentType.BASELINE, AIAgentType.IMPROVED):
        for diff in (Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD):
            for bundle in cases:
                for seed in seeds:
                    records.append(simulate_single_run(bundle, agent_type, diff, seed, max_turns=max_turns))
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    summary: dict[str, dict[str, Any]] = {}
    for agent_type in (AIAgentType.BASELINE, AIAgentType.IMPROVED):
        for diff in (Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD):
            key = f"{agent_type.value}_{diff.value}"
            sub = [r for r in records if r["agent"] == agent_type.value and r["difficulty"] == diff.value]
            n = len(sub)
            summary[key] = {
                "runs": n,
                "correct_rate": round(sum(1 for r in sub if r["outcome"] == "correct") / n, 4),
                "false_accusation_rate": round(sum(1 for r in sub if r["outcome"] == "false_accusation") / n, 4),
                "inconclusive_rate": round(sum(1 for r in sub if r["outcome"] == "inconclusive") / n, 4),
                "avg_actions": round(sum(r["actions"] for r in sub) / n, 2),
                "avg_time_ms": round(sum(r["decision_time_ms"] for r in sub) / n, 3),
            }

    return {
        "seeds": list(seeds),
        "max_turns": max_turns,
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
        "summary": summary,
    }


def _print_table(title: str, report: dict[str, Any]) -> None:
    print(f"\n=== {title} (max_turns={report['max_turns']}, peak_mem={report['peak_memory_kb']} KB) ===")
    print(f"{'Agent / Difficulty':<22} {'Correct':>9} {'FalseAcc':>9} {'Inconc':>9} {'AvgAct':>8} {'AvgMs':>8}")
    print("-" * 70)
    for k, v in report["summary"].items():
        print(
            f"{k:<22} {v['correct_rate']*100:>8.1f}% {v['false_accusation_rate']*100:>8.1f}% "
            f"{v['inconclusive_rate']*100:>8.1f}% {v['avg_actions']:>8.2f} {v['avg_time_ms']:>8.3f}"
        )


def evaluate_learning_progression(
    eval_seeds: tuple[int, ...] = tuple(range(500, 515)),
    max_turns: int = 5,
) -> dict[str, Any]:
    """Compare Untrained (0 ep) vs Partially Trained (15 ep) vs Experienced (60 ep) on held-out procedural cases."""
    eval_cases = [generate_case(seed=s, avoid_repetition=False)[0] for s in eval_seeds]
    stages: dict[str, int] = {"untrained_0ep": 0, "partial_15ep": 15, "experienced_60ep": 60}
    results: dict[str, dict[str, Any]] = {}

    for label, target_ep in stages.items():
        mem = LearningMemory()
        if target_ep > 0:
            trainer = SelfPlayTrainer(memory=mem, base_seed=20000)
            for ep in range(target_ep):
                trainer.run_single_episode(difficulty=Difficulty.HARD, seed=20000 + ep, epsilon=0.18)
            mem.replay_step(batch_size=12, seed=20000)

        runs: list[dict[str, Any]] = []
        for idx, bundle in enumerate(eval_cases):
            eng = InvestigationEngine(
                bundle=bundle,
                mode=GameMode.DETECTIVE,
                difficulty=Difficulty.HARD,
                agent_type=AIAgentType.IMPROVED,
                seed=eval_seeds[idx],
                max_turns=max_turns,
                memory=mem,
            )
            ai = ImprovedDetectiveAI(difficulty=Difficulty.HARD, seed=eval_seeds[idx], memory=mem)
            t0 = time.perf_counter()
            while not eng.finished and eng.player_obs.turn < max_turns:
                act = ai.choose_action(eng.player_obs)
                if act.action_type == "search_location" and act.target_id:
                    eng.player_search_location(act.target_id)
                elif act.action_type == "examine_evidence" and act.target_id:
                    eng.player_examine_evidence(act.target_id)
                elif act.action_type == "interrogate" and act.target_id:
                    from mindheist.config import QuestionStyle
                    eng.player_interrogate(act.target_id, QuestionStyle(act.secondary_id or "press"))
                elif act.action_type == "present_evidence" and act.target_id and act.secondary_id:
                    eng.player_present_evidence(act.target_id, act.secondary_id)
                elif act.action_type == "inconclusive":
                    eng.player_accuse(None)
                    break
                elif act.action_type == "accuse":
                    eng.player_accuse(act.target_id)
                    break
            if not eng.finished:
                b = ai.evaluate_beliefs(eng.player_obs)
                eng.player_accuse(b.top_suspect_id if b.confidence >= 0.50 else None)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert eng.player_result is not None
            runs.append({
                "outcome": eng.player_result.outcome,
                "actions": eng.player_result.actions_taken,
                "ms": elapsed_ms,
            })

        n = len(runs)
        results[label] = {
            "training_episodes": target_ep,
            "eval_cases": n,
            "correct_rate": round(sum(1 for r in runs if r["outcome"] == "correct") / n, 4),
            "false_accusation_rate": round(sum(1 for r in runs if r["outcome"] == "false_accusation") / n, 4),
            "inconclusive_rate": round(sum(1 for r in runs if r["outcome"] == "inconclusive") / n, 4),
            "avg_actions": round(sum(r["actions"] for r in runs) / n, 2),
            "avg_time_ms": round(sum(r["ms"] for r in runs) / n, 3),
        }
    return results


def main() -> None:
    full_report = run_benchmark(max_turns=16)
    constrained_report = run_benchmark(max_turns=5)
    learning_prog = evaluate_learning_progression()
    combined = {
        "full_budget": full_report,
        "constrained_budget": constrained_report,
        "learning_progression": learning_prog,
    }
    out_path = ROOT_DIR / "evaluation" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    _print_table("Full Investigation Budget", full_report)
    _print_table("Constrained Budget (Incomplete Information)", constrained_report)
    print("\n=== Learning Progression (Held-out Procedural Cases, max_turns=5, Hard) ===")
    print(f"{'Stage':<20} {'TrainEp':>8} {'Correct':>9} {'FalseAcc':>9} {'Inconc':>9} {'AvgAct':>8}")
    print("-" * 68)
    for k, v in learning_prog.items():
        print(
            f"{k:<20} {v['training_episodes']:>8} {v['correct_rate']*100:>8.1f}% "
            f"{v['false_accusation_rate']*100:>8.1f}% {v['inconclusive_rate']*100:>8.1f}% {v['avg_actions']:>8.2f}"
        )


if __name__ == "__main__":
    main()
