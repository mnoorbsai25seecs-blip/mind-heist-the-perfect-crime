"""Pure-Python game engine supporting all three Player-vs-AI modes."""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any

from mindheist.ai.adversarial_ai import (
    ExpectimaxDetectiveAI,
    ExpectiminimaxDetectiveAI,
    MinimaxDetectiveAI,
)
from mindheist.ai.baseline_ai import BaselineDetectiveAI
from mindheist.ai.detective_base import BaseDetectiveAI, PlannedAction
from mindheist.ai.improved_ai import ImprovedDetectiveAI
from mindheist.ai.learning import LearningMemory, load_learning_memory, save_learning_memory
from mindheist.ai.suspect_ai import SuspectAI
from mindheist.config import (
    AIAgentType,
    Difficulty,
    GameMode,
    QuestionStyle,
    SearchStrategy,
    SuspectResponseType,
)
from mindheist.models import (
    AccusationResult,
    CaseBundle,
    ContradictionRecord,
    DetectiveBeliefState,
    DetectiveObservation,
    InvestigationLogEntry,
    StatementClaim,
)


def create_detective_ai(
    agent_type: AIAgentType,
    difficulty: Difficulty,
    seed: int,
    memory: LearningMemory | None = None,
    search_strategy: SearchStrategy = SearchStrategy.ASTAR,
) -> BaseDetectiveAI:
    if agent_type == AIAgentType.BASELINE:
        return BaselineDetectiveAI(difficulty=difficulty, seed=seed, search_strategy=search_strategy)
    if agent_type == AIAgentType.MINIMAX:
        return MinimaxDetectiveAI(difficulty=difficulty, seed=seed, search_strategy=search_strategy)
    if agent_type == AIAgentType.EXPECTIMAX:
        return ExpectimaxDetectiveAI(difficulty=difficulty, seed=seed, search_strategy=search_strategy)
    if agent_type == AIAgentType.EXPECTIMINIMAX:
        return ExpectiminimaxDetectiveAI(difficulty=difficulty, seed=seed, search_strategy=search_strategy)
    return ImprovedDetectiveAI(difficulty=difficulty, seed=seed, memory=memory, search_strategy=search_strategy)


@dataclass
class SuspectPrompt:
    """Active question posed by the AI Detective to the human player in Mode 2."""

    turn: int
    prompt_text: str
    related_evidence_id: str | None = None
    available_responses: list[tuple[SuspectResponseType, str]] = field(default_factory=list)


class InvestigationEngine:
    """Manages game state, legal actions, AI turns, and outcomes across all 3 modes."""

    def __init__(
        self,
        bundle: CaseBundle,
        mode: GameMode,
        difficulty: Difficulty,
        agent_type: AIAgentType = AIAgentType.IMPROVED,
        player_suspect_id: str | None = None,
        seed: int = 42,
        max_turns: int = 16,
        memory: LearningMemory | None = None,
        search_strategy: SearchStrategy = SearchStrategy.ASTAR,
        ai2_agent_type: AIAgentType = AIAgentType.BASELINE,
        ai2_search_strategy: SearchStrategy = SearchStrategy.BFS,
    ) -> None:
        self.bundle = bundle
        self.mode = mode
        self.difficulty = difficulty
        self.agent_type = agent_type
        self.search_strategy = search_strategy
        self.ai2_agent_type = ai2_agent_type
        self.ai2_search_strategy = ai2_search_strategy
        self.seed = seed
        self.max_turns = max_turns
        self.rng = random.Random(seed)
        self.memory: LearningMemory = memory if memory is not None else load_learning_memory()

        # AI suspicion privacy: hidden by default in player modes; visible in AI vs AI spectator mode
        self.ai_analysis_revealed: bool = (mode == GameMode.AI_VS_AI)

        # Observations (strictly public info)
        self.player_obs = DetectiveObservation(case=bundle.public, turn=0, max_turns=max_turns)
        self.rival_obs = DetectiveObservation(case=bundle.public, turn=0, max_turns=max_turns)

        # AI agents
        self.assistant_ai: BaseDetectiveAI = create_detective_ai(
            agent_type, difficulty, seed, memory=self.memory, search_strategy=search_strategy
        )
        r_type = ai2_agent_type if mode == GameMode.AI_VS_AI else (AIAgentType.BASELINE if difficulty == Difficulty.EASY else agent_type)
        r_search = ai2_search_strategy if mode == GameMode.AI_VS_AI else search_strategy
        self.rival_ai: BaseDetectiveAI = create_detective_ai(
            r_type,
            difficulty,
            seed + 101,
            memory=self.memory,
            search_strategy=r_search,
        )
        self.suspect_ai = SuspectAI(difficulty=difficulty, seed=seed + 202)

        # Mode 2 (Suspect Mode) state
        if player_suspect_id and player_suspect_id in bundle.truth.suspect_privates:
            self.player_suspect_id = player_suspect_id
        else:
            self.player_suspect_id = bundle.public.suspects[0].id
        self.pending_suspect_prompt: SuspectPrompt | None = None
        self.player_deflections: int = 0
        self.player_truths: int = 0
        self.player_evasions: int = 0

        # Logs & terminal state
        self.log: list[InvestigationLogEntry] = [
            InvestigationLogEntry(
                turn=0,
                actor="system",
                action_type="briefing",
                summary=f"Case opened: {bundle.public.title} ({mode.value.title()} Mode, {difficulty.value.title()}).",
                details=bundle.public.crime_summary,
            )
        ]
        self.last_dialogue: str = "Select a location to search or a suspect to question."
        self.finished: bool = False
        self.player_result: AccusationResult | None = None
        self.rival_result: AccusationResult | None = None
        self.winner: str | None = None  # "player", "ai", "draw"

        if self.mode == GameMode.SUSPECT:
            s_prof = self.get_suspect_profile(self.player_suspect_id)
            s_priv = self.bundle.truth.suspect_privates[self.player_suspect_id]
            role_tag = "CULPRIT" if s_priv.is_culprit else "INNOCENT"
            self.last_dialogue = (
                f"You are {s_prof.name} ({s_prof.role}) [{role_tag}]. "
                f"Your secret: {s_priv.secret}"
            )
            self._advance_ai_detective_until_player_prompt()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def get_suspect_profile(self, suspect_id: str):
        for s in self.bundle.public.suspects:
            if s.id == suspect_id:
                return s
        raise KeyError(f"Unknown suspect_id: {suspect_id}")

    def get_location(self, location_id: str):
        for loc in self.bundle.public.locations:
            if loc.id == location_id:
                return loc
        raise KeyError(f"Unknown location_id: {location_id}")

    def set_ai_config(self, agent_type: AIAgentType, search_strategy: SearchStrategy) -> None:
        """Hot-swap the active Detective AI model and Search algorithm mid-investigation."""
        self.agent_type = agent_type
        self.search_strategy = search_strategy
        self.assistant_ai = create_detective_ai(
            agent_type, self.difficulty, self.seed, memory=self.memory, search_strategy=search_strategy
        )
        self.rival_ai = create_detective_ai(
            AIAgentType.BASELINE if (self.difficulty == Difficulty.EASY and agent_type == AIAgentType.IMPROVED) else agent_type,
            self.difficulty,
            self.seed + 101,
            memory=self.memory,
            search_strategy=search_strategy,
        )
        self._record_log(
            "system",
            "ai_config",
            f"Switched AI Model to {self.assistant_ai.name} with {search_strategy.value.upper()} search.",
        )

    def set_ai2_config(self, agent_type: AIAgentType, search_strategy: SearchStrategy) -> None:
        """Hot-swap AI 2 (Rival / Arena opponent) model and Search algorithm."""
        self.ai2_agent_type = agent_type
        self.ai2_search_strategy = search_strategy
        self.rival_ai = create_detective_ai(
            agent_type, self.difficulty, self.seed + 101, memory=self.memory, search_strategy=search_strategy
        )
        self._record_log(
            "system",
            "ai2_config",
            f"Switched AI 2 to {self.rival_ai.name} with {search_strategy.value.upper()} search.",
        )

    def step_ai_vs_ai_turn(self) -> str:
        """Advance one round in Mode 4 (AI vs AI Arena): AI 1 acts, then AI 2 acts."""
        if self.mode != GameMode.AI_VS_AI or self.finished:
            return "AI vs AI round complete."

        msgs: list[str] = []
        if self.player_result is None and self.player_obs.turn < self.max_turns:
            act1 = self._step_ai_detective(self.assistant_ai, self.player_obs, actor="ai_1")
            msgs.append(f"AI 1: {act1.action_type}")
        if not self.finished and self.rival_result is None and self.rival_obs.turn < self.max_turns:
            act2 = self._step_ai_detective(self.rival_ai, self.rival_obs, actor="ai_2")
            msgs.append(f"AI 2: {act2.action_type}")

        if not self.finished and (
            (self.player_result is not None or self.player_obs.turn >= self.max_turns)
            and (self.rival_result is not None or self.rival_obs.turn >= self.max_turns)
        ):
            self.finished = True
            self._resolve_rival_comparison()

        summary = " | ".join(msgs) if msgs else "Both AI agents have concluded."
        self.last_dialogue = summary
        return summary

    def get_player_beliefs(self) -> DetectiveBeliefState:
        return self.assistant_ai.evaluate_beliefs(self.player_obs)

    def get_rival_beliefs(self) -> DetectiveBeliefState:
        return self.rival_ai.evaluate_beliefs(self.rival_obs)

    def _record_log(self, actor: str, action_type: str, summary: str, details: str = "") -> None:
        self.log.append(
            InvestigationLogEntry(
                turn=self.player_obs.turn,
                actor=actor,
                action_type=action_type,
                summary=summary,
                details=details,
            )
        )

    # ------------------------------------------------------------------
    # Shared Detective Action Execution (used by Player, Rival AI, Mode 2 AI)
    # ------------------------------------------------------------------
    def _exec_search_location(self, obs: DetectiveObservation, actor: str, location_id: str) -> str:
        loc = self.get_location(location_id)
        obs.searched_locations.add(location_id)
        newly_found: list[str] = []
        for eid in loc.evidence_ids:
            if eid not in obs.discovered_evidence:
                obs.discovered_evidence.add(eid)
                newly_found.append(obs.case.evidence_catalog[eid].name)
        if newly_found:
            msg = f"Searched {loc.name}: found {', '.join(newly_found)}."
        else:
            msg = f"Searched {loc.name}: no additional items found."
        self._record_log(actor, "search_location", msg, loc.ambient_note)
        return msg

    def _exec_examine_evidence(self, obs: DetectiveObservation, actor: str, evidence_id: str) -> str:
        if evidence_id not in obs.discovered_evidence:
            raise ValueError(f"Cannot examine undiscovered evidence: {evidence_id}")
        ev = obs.case.evidence_catalog[evidence_id]
        obs.examined_evidence.add(evidence_id)
        # Check if examining this evidence contradicts any already-revealed suspect claims
        for sid, claims in obs.revealed_claims.items():
            for c in claims:
                if c.id in ev.contradicts_claim_ids or c.contradicted_by_evidence_id == ev.id:
                    self._add_contradiction(obs, ev.id, sid, c.id, f"{ev.name} refutes {sid}'s claim on {c.topic}.")
        msg = f"Examined {ev.name}: {ev.examination_detail}"
        self._record_log(actor, "examine_evidence", f"Examined {ev.name}.", ev.examination_detail)
        return msg

    def _exec_interrogate(
        self,
        obs: DetectiveObservation,
        actor: str,
        suspect_id: str,
        style: QuestionStyle,
    ) -> str:
        suspect = self.get_suspect_profile(suspect_id)
        private = self.bundle.truth.suspect_privates[suspect_id]
        count = obs.questioned_counts.get(suspect_id, 0)
        already_ids = {c.id for c in obs.revealed_claims.get(suspect_id, [])}

        reply = self.suspect_ai.respond_to_question(
            suspect=suspect,
            private=private,
            style=style,
            times_questioned=count,
            already_revealed_ids=already_ids,
        )
        obs.questioned_counts[suspect_id] = count + 1
        if reply.revealed_claim:
            obs.revealed_claims.setdefault(suspect_id, []).append(reply.revealed_claim)
            # Check against already examined evidence
            for eid in obs.examined_evidence:
                ev = obs.case.evidence_catalog[eid]
                if reply.revealed_claim.id in ev.contradicts_claim_ids or reply.revealed_claim.contradicted_by_evidence_id == eid:
                    self._add_contradiction(
                        obs,
                        eid,
                        suspect_id,
                        reply.revealed_claim.id,
                        f"{suspect.name}'s {reply.revealed_claim.topic} claim contradicts {ev.name}.",
                    )
        if reply.evasive:
            obs.suspect_evasion_flags[suspect_id] = obs.suspect_evasion_flags.get(suspect_id, 0) + 1
        if reply.secret_hinted:
            obs.suspect_secret_flags[suspect_id] = True

        self._record_log(actor, "interrogate", f"Questioned {suspect.name} ({style.value}).", reply.text)
        return reply.text

    def _exec_present_evidence(
        self,
        obs: DetectiveObservation,
        actor: str,
        suspect_id: str,
        evidence_id: str,
    ) -> str:
        if evidence_id not in obs.discovered_evidence:
            raise ValueError(f"Cannot present undiscovered evidence: {evidence_id}")
        suspect = self.get_suspect_profile(suspect_id)
        private = self.bundle.truth.suspect_privates[suspect_id]
        ev = obs.case.evidence_catalog[evidence_id]
        already_ids = {c.id for c in obs.revealed_claims.get(suspect_id, [])}

        obs.presented_pairs.add((suspect_id, evidence_id))
        obs.examined_evidence.add(evidence_id)

        reply = self.suspect_ai.respond_to_evidence(
            suspect=suspect,
            private=private,
            evidence=ev,
            already_revealed_ids=already_ids,
        )
        if reply.revealed_claim:
            obs.revealed_claims.setdefault(suspect_id, []).append(reply.revealed_claim)
        if reply.contradiction_triggered:
            c_id = reply.revealed_claim.id if reply.revealed_claim else (ev.contradicts_claim_ids[0] if ev.contradicts_claim_ids else "direct")
            self._add_contradiction(obs, ev.id, suspect_id, c_id, f"{ev.name} directly contradicts {suspect.name}.")
        if reply.evasive:
            obs.suspect_evasion_flags[suspect_id] = obs.suspect_evasion_flags.get(suspect_id, 0) + 1

        self._record_log(actor, "present_evidence", f"Presented {ev.name} to {suspect.name}.", reply.text)
        return reply.text

    @staticmethod
    def _add_contradiction(
        obs: DetectiveObservation,
        evidence_id: str,
        suspect_id: str,
        claim_id: str,
        description: str,
    ) -> None:
        for existing in obs.contradictions:
            if existing.evidence_id == evidence_id and existing.suspect_id == suspect_id and existing.claim_id == claim_id:
                return
        obs.contradictions.append(
            ContradictionRecord(
                evidence_id=evidence_id,
                suspect_id=suspect_id,
                claim_id=claim_id,
                description=description,
                severity=1.0,
            )
        )

    # ------------------------------------------------------------------
    # Player Actions (Mode 1: Detective & Mode 3: Rival)
    # ------------------------------------------------------------------
    def _check_player_turn_available(self) -> str | None:
        if self.finished or self.mode == GameMode.SUSPECT:
            return "Action unavailable in current state."
        if self.player_obs.turn >= self.max_turns:
            return f"Turn limit reached ({self.max_turns}/{self.max_turns}). Proceed to Accuse! to close the case."
        return None

    def player_search_location(self, location_id: str) -> str:
        err = self._check_player_turn_available()
        if err:
            return err
        self.player_obs.turn += 1
        msg = self._exec_search_location(self.player_obs, "player", location_id)
        self.last_dialogue = msg
        self._after_player_turn_in_rival()
        return msg

    def player_examine_evidence(self, evidence_id: str) -> str:
        err = self._check_player_turn_available()
        if err:
            return err
        self.player_obs.turn += 1
        msg = self._exec_examine_evidence(self.player_obs, "player", evidence_id)
        self.last_dialogue = msg
        self._after_player_turn_in_rival()
        return msg

    def player_interrogate(self, suspect_id: str, style: QuestionStyle) -> str:
        err = self._check_player_turn_available()
        if err:
            return err
        self.player_obs.turn += 1
        msg = self._exec_interrogate(self.player_obs, "player", suspect_id, style)
        self.last_dialogue = msg
        self._after_player_turn_in_rival()
        return msg

    def player_present_evidence(self, suspect_id: str, evidence_id: str) -> str:
        err = self._check_player_turn_available()
        if err:
            return err
        self.player_obs.turn += 1
        msg = self._exec_present_evidence(self.player_obs, "player", suspect_id, evidence_id)
        self.last_dialogue = msg
        self._after_player_turn_in_rival()
        return msg

    def player_accuse(self, suspect_id: str | None) -> AccusationResult:
        """Finalize the player's accusation (or declare inconclusive if suspect_id is None)."""
        if self.finished:
            assert self.player_result is not None
            return self.player_result

        actual = self.bundle.truth.culprit_id
        beliefs = self.get_player_beliefs()
        conf = beliefs.suspicion.get(suspect_id, 0.0) if suspect_id else 0.0

        if suspect_id is None:
            outcome = "inconclusive"
            reason = "Player declared the investigation inconclusive due to insufficient proof."
        elif suspect_id == actual:
            outcome = "correct"
            reason = f"Correctly identified {self.get_suspect_profile(actual).name} as the culprit!"
        else:
            outcome = "false_accusation"
            reason = (
                f"Falsely accused {self.get_suspect_profile(suspect_id).name}. "
                f"The true culprit was {self.get_suspect_profile(actual).name}."
            )

        self.player_result = AccusationResult(
            accused_suspect_id=suspect_id,
            actual_culprit_id=actual,
            outcome=outcome,
            confidence=conf,
            reason=reason,
            actions_taken=self.player_obs.turn,
        )
        self.finished = True
        self._record_log("player", "accuse", reason)

        if self.mode == GameMode.RIVAL:
            self._resolve_rival_comparison()
        else:
            self.winner = "player" if outcome == "correct" else "ai"
        return self.player_result

    # ------------------------------------------------------------------
    # Mode 3: Rival Investigation Turn & Fair Interaction
    # ------------------------------------------------------------------
    def _after_player_turn_in_rival(self) -> None:
        if self.mode != GameMode.RIVAL or self.finished:
            return
        if self.rival_result is not None or self.rival_obs.turn >= self.max_turns:
            return
        # Share public progress cues fairly: if player examined evidence, Rival AI hears
        # that a lead at that location drew attention (without leaking culprit)
        self.rival_obs.rival_discovered_evidence = set(self.player_obs.examined_evidence)
        self._step_ai_detective(self.rival_ai, self.rival_obs, actor="rival_ai")

    def _step_ai_detective(self, ai: BaseDetectiveAI, obs: DetectiveObservation, actor: str) -> PlannedAction:
        obs.turn += 1
        action = ai.choose_action(obs)
        if action.action_type == "search_location" and action.target_id:
            self._exec_search_location(obs, actor, action.target_id)
        elif action.action_type == "examine_evidence" and action.target_id:
            self._exec_examine_evidence(obs, actor, action.target_id)
        elif action.action_type == "interrogate" and action.target_id:
            style = QuestionStyle(action.secondary_id) if action.secondary_id else QuestionStyle.PRESS
            self._exec_interrogate(obs, actor, action.target_id, style)
        elif action.action_type == "present_evidence" and action.target_id and action.secondary_id:
            self._exec_present_evidence(obs, actor, action.target_id, action.secondary_id)
        elif action.action_type in ("accuse", "inconclusive"):
            actual = self.bundle.truth.culprit_id
            beliefs = ai.evaluate_beliefs(obs)
            if action.action_type == "inconclusive" or action.target_id is None:
                outcome = "inconclusive"
                reason = f"{ai.name} declared the case inconclusive."
            elif action.target_id == actual:
                outcome = "correct"
                reason = f"{ai.name} correctly accused {self.get_suspect_profile(actual).name}!"
            else:
                outcome = "false_accusation"
                reason = f"{ai.name} falsely accused {self.get_suspect_profile(action.target_id).name}."

            res = AccusationResult(
                accused_suspect_id=action.target_id,
                actual_culprit_id=actual,
                outcome=outcome,
                confidence=beliefs.confidence,
                reason=reason,
                actions_taken=obs.turn,
            )
            if self.mode == GameMode.RIVAL:
                self.rival_result = res
                self._record_log(actor, "accuse", reason)
                if outcome == "correct":
                    self.finished = True
                    self._resolve_rival_comparison()
            elif self.mode == GameMode.AI_VS_AI:
                if actor == "ai_1":
                    self.player_result = res
                else:
                    self.rival_result = res
                self._record_log(actor, "accuse", reason)
                if outcome == "correct" or (self.player_result is not None and self.rival_result is not None):
                    self.finished = True
                    self._resolve_rival_comparison()
            elif self.mode == GameMode.SUSPECT:
                self.rival_result = res
                self.finished = True
                self._resolve_suspect_mode_outcome()
                self.memory.record_episode_outcome(
                    difficulty=self.difficulty,
                    outcome=res.outcome,
                    actions_taken=res.actions_taken,
                    actions_used=[],
                    is_player_game=True,
                )
                save_learning_memory(self.memory)
        return action

    def _resolve_rival_comparison(self) -> None:
        if self.player_result is None:
            p_belief = self.get_player_beliefs()
            self.player_result = AccusationResult(
                accused_suspect_id=p_belief.top_suspect_id,
                actual_culprit_id=self.bundle.truth.culprit_id,
                outcome="inconclusive",
                confidence=p_belief.confidence,
                reason=f"{self.assistant_ai.name} had not finalized an accusation before {self.rival_ai.name} closed the case.",
                actions_taken=self.player_obs.turn,
            )
        if self.rival_result is None:
            # Rival hasn't accused yet; evaluate its current best belief
            r_belief = self.get_rival_beliefs()
            self.rival_result = AccusationResult(
                accused_suspect_id=r_belief.top_suspect_id,
                actual_culprit_id=self.bundle.truth.culprit_id,
                outcome="inconclusive",
                confidence=r_belief.confidence,
                reason="Rival AI had not finalized an accusation before the player closed the case.",
                actions_taken=self.rival_obs.turn,
            )
        p_ok = self.player_result is not None and self.player_result.outcome == "correct"
        r_ok = self.rival_result is not None and self.rival_result.outcome == "correct"
        if p_ok and not r_ok:
            self.winner = "player"
        elif r_ok and not p_ok:
            self.winner = "ai"
        elif p_ok and r_ok:
            p_turns = self.player_result.actions_taken if self.player_result else 99
            r_turns = self.rival_result.actions_taken if self.rival_result else 99
            self.winner = "player" if p_turns <= r_turns else "ai"
        else:
            self.winner = "draw"

    # ------------------------------------------------------------------
    # Mode 2: Suspect Mode (Player is a Suspect, AI is the Detective)
    # ------------------------------------------------------------------
    def _advance_ai_detective_until_player_prompt(self) -> None:
        """Run AI Detective steps until it questions the player or reaches a conclusion."""
        while not self.finished:
            if self.rival_obs.turn >= self.max_turns:
                self._step_ai_detective(self.rival_ai, self.rival_obs, actor="detective_ai")
                break
            action = self.rival_ai.choose_action(self.rival_obs)
            # If AI targets the player suspect, pause and present an interactive prompt!
            if action.action_type in ("interrogate", "present_evidence") and action.target_id == self.player_suspect_id:
                self.rival_obs.turn += 1
                self.pending_suspect_prompt = self._build_suspect_prompt(action)
                self._record_log("detective_ai", "question_player", self.pending_suspect_prompt.prompt_text)
                return
            self._step_ai_detective(self.rival_ai, self.rival_obs, actor="detective_ai")
            # Periodically ensure AI also questions the player directly
            if (
                not self.finished
                and self.rival_obs.turn % 3 == 0
                and self.rival_obs.questioned_counts.get(self.player_suspect_id, 0) < 3
            ):
                self.rival_obs.turn += 1
                ev_id = next(iter(self.rival_obs.examined_evidence), None)
                fake_action = PlannedAction(
                    "present_evidence" if ev_id else "interrogate",
                    target_id=self.player_suspect_id,
                    secondary_id=ev_id,
                )
                self.pending_suspect_prompt = self._build_suspect_prompt(fake_action)
                self._record_log("detective_ai", "question_player", self.pending_suspect_prompt.prompt_text)
                return

    def _build_suspect_prompt(self, action: PlannedAction) -> SuspectPrompt:
        s_prof = self.get_suspect_profile(self.player_suspect_id)
        ev_id = action.secondary_id if action.action_type == "present_evidence" else None
        if ev_id and ev_id in self.bundle.public.evidence_catalog:
            ev = self.bundle.public.evidence_catalog[ev_id]
            prompt_text = (
                f"AI Detective confronts you ({s_prof.name}) with [{ev.name}]: "
                f"\"{ev.summary} How do you explain this?\""
            )
            options = [
                (SuspectResponseType.TRUTH, "Give a truthful, direct account"),
                (SuspectResponseType.EXPLAIN_EVIDENCE, f"Explain away {ev.name} plausibly"),
                (SuspectResponseType.CONCEAL_SECRET, "Conceal your personal secret & stay brief"),
                (SuspectResponseType.EVASIVE, "Give a vague, non-committal answer"),
                (SuspectResponseType.CHALLENGE, "Challenge the detective & point to another suspect"),
            ]
        else:
            prompt_text = (
                f"AI Detective questions you ({s_prof.name}): "
                f"\"Walk me through your alibi ({s_prof.public_alibi}) and any conflicts.\""
            )
            options = [
                (SuspectResponseType.TRUTH, "Tell the truth about your whereabouts"),
                (SuspectResponseType.CONCEAL_SECRET, "Stick to your cover story to hide your secret"),
                (SuspectResponseType.EVASIVE, "Give an evasive answer"),
                (SuspectResponseType.CHALLENGE, "Challenge the detective's line of questioning"),
            ]
        return SuspectPrompt(
            turn=self.rival_obs.turn,
            prompt_text=prompt_text,
            related_evidence_id=ev_id,
            available_responses=options,
        )

    def submit_suspect_response(self, response_type: SuspectResponseType) -> str:
        """Process the human suspect's response in Mode 2 and advance AI Detective."""
        if self.mode != GameMode.SUSPECT or self.finished or self.pending_suspect_prompt is None:
            return "No active interrogation prompt."

        prompt = self.pending_suspect_prompt
        self.pending_suspect_prompt = None
        obs = self.rival_obs
        sid = self.player_suspect_id
        s_prof = self.get_suspect_profile(sid)
        s_priv = self.bundle.truth.suspect_privates[sid]
        obs.questioned_counts[sid] = obs.questioned_counts.get(sid, 0) + 1

        if prompt.related_evidence_id:
            obs.presented_pairs.add((sid, prompt.related_evidence_id))

        if response_type == SuspectResponseType.TRUTH:
            self.player_truths += 1
            if s_priv.is_culprit:
                # Telling full truth as culprit leaks a contradiction
                if s_priv.claims:
                    c = s_priv.claims[0]
                    obs.revealed_claims.setdefault(sid, []).append(c)
                    if prompt.related_evidence_id:
                        self._add_contradiction(obs, prompt.related_evidence_id, sid, c.id, f"{s_prof.name}'s statement conflicts with evidence.")
                msg = "You answered truthfully—but your timeline left a dangerous gap for the detective."
            else:
                # Clear evasion if innocent & cooperative
                obs.suspect_evasion_flags[sid] = max(0, obs.suspect_evasion_flags.get(sid, 0) - 1)
                msg = "You gave a candid, consistent answer that reassured the AI Detective."
        elif response_type == SuspectResponseType.EVASIVE:
            self.player_evasions += 1
            obs.suspect_evasion_flags[sid] = obs.suspect_evasion_flags.get(sid, 0) + 1
            msg = "Your evasive answer raised the AI Detective's suspicion."
        elif response_type == SuspectResponseType.CONCEAL_SECRET:
            obs.suspect_secret_flags[sid] = True
            if prompt.related_evidence_id:
                ev = self.bundle.public.evidence_catalog[prompt.related_evidence_id]
                if sid in ev.implicated_suspect_ids:
                    obs.suspect_evasion_flags[sid] = obs.suspect_evasion_flags.get(sid, 0) + 1
            msg = "You concealed your personal secret, keeping the detective guessing."
        elif response_type == SuspectResponseType.EXPLAIN_EVIDENCE:
            if s_priv.is_culprit and prompt.related_evidence_id:
                ev = self.bundle.public.evidence_catalog[prompt.related_evidence_id]
                if ev.reliability >= 0.90:
                    self._add_contradiction(obs, ev.id, sid, "explained_away", f"Forensic reliability of {ev.name} undermined {s_prof.name}'s explanation.")
                    msg = f"You tried to explain {ev.name}, but the forensic details didn't fully hold up."
                else:
                    msg = f"You offered a plausible explanation for {ev.name}."
            else:
                obs.suspect_evasion_flags[sid] = max(0, obs.suspect_evasion_flags.get(sid, 0) - 1)
                msg = "Your explanation defused the suspicious evidence."
        else:  # CHALLENGE
            self.player_deflections += 1
            if self.difficulty == Difficulty.HARD:
                obs.suspect_evasion_flags[sid] = obs.suspect_evasion_flags.get(sid, 0) + 1
                msg = "You challenged the detective aggressively; at Hard difficulty, the AI noted your defensiveness."
            else:
                msg = "You challenged the detective and redirected attention toward other suspects."

        self._record_log("player", f"suspect_{response_type.value}", msg)
        self.memory.record_player_behavior(response_type.value)
        self.last_dialogue = msg
        self._advance_ai_detective_until_player_prompt()
        return msg

    def _resolve_suspect_mode_outcome(self) -> None:
        assert self.rival_result is not None
        s_priv = self.bundle.truth.suspect_privates[self.player_suspect_id]
        accused = self.rival_result.accused_suspect_id
        if s_priv.is_culprit:
            # Guilty player wins if AI detective did NOT accuse them
            player_won = accused != self.player_suspect_id
        else:
            # Innocent player wins if AI detective did NOT falsely accuse them
            player_won = accused != self.player_suspect_id
        self.winner = "player" if player_won else "ai"
        self.player_result = self.rival_result

    # ------------------------------------------------------------------
    # Serialization for Save / Load
    # ------------------------------------------------------------------
    def to_snapshot(self) -> dict[str, Any]:
        return {
            "case_id": self.bundle.public.case_id,
            "mode": self.mode.value,
            "difficulty": self.difficulty.value,
            "agent_type": self.agent_type.value,
            "search_strategy": self.search_strategy.value,
            "player_suspect_id": self.player_suspect_id,
            "seed": self.seed,
            "max_turns": self.max_turns,
            "ai_analysis_revealed": self.ai_analysis_revealed,
            "player_obs": self.player_obs.to_dict(),
            "rival_obs": self.rival_obs.to_dict(),
            "last_dialogue": self.last_dialogue,
            "finished": self.finished,
            "winner": self.winner,
            "log": [
                {
                    "turn": e.turn,
                    "actor": e.actor,
                    "action_type": e.action_type,
                    "summary": e.summary,
                    "details": e.details,
                }
                for e in self.log
            ],
        }

    @staticmethod
    def _restore_obs(obs: DetectiveObservation, data: dict[str, Any]) -> None:
        obs.turn = int(data.get("turn", 0))
        obs.searched_locations = set(data.get("searched_locations", []))
        obs.discovered_evidence = set(data.get("discovered_evidence", []))
        obs.examined_evidence = set(data.get("examined_evidence", []))
        obs.questioned_counts = {str(k): int(v) for k, v in data.get("questioned_counts", {}).items()}
        obs.presented_pairs = {
            (str(p[0]), str(p[1])) for p in data.get("presented_pairs", []) if len(p) == 2
        }
        obs.suspect_evasion_flags = {str(k): int(v) for k, v in data.get("suspect_evasion_flags", {}).items()}
        obs.suspect_secret_flags = {str(k): bool(v) for k, v in data.get("suspect_secret_flags", {}).items()}
        obs.rival_discovered_evidence = set(data.get("rival_discovered_evidence", []))
        obs.contradictions = [
            ContradictionRecord(
                evidence_id=str(c["evidence_id"]),
                suspect_id=str(c["suspect_id"]),
                claim_id=str(c["claim_id"]),
                description=str(c["description"]),
                severity=float(c.get("severity", 1.0)),
            )
            for c in data.get("contradictions", [])
            if isinstance(c, dict)
        ]
        raw_claims = data.get("revealed_claims", {})
        if isinstance(raw_claims, dict):
            obs.revealed_claims = {
                str(sid): [
                    StatementClaim(
                        id=str(cl["id"]),
                        suspect_id=str(cl["suspect_id"]),
                        topic=str(cl["topic"]),
                        claim_text=str(cl["claim_text"]),
                        truthful=bool(cl["truthful"]),
                        contradicted_by_evidence_id=cl.get("contradicted_by_evidence_id"),
                        reveals_if_pressed=str(cl.get("reveals_if_pressed", "")),
                        confront_reaction=str(cl.get("confront_reaction", "")),
                    )
                    for cl in claims
                    if isinstance(cl, dict)
                ]
                for sid, claims in raw_claims.items()
            }

    def restore_from_snapshot(self, snap: dict[str, Any]) -> None:
        """Restore full observation, log, and UI state from a saved snapshot."""
        if "player_obs" in snap:
            self._restore_obs(self.player_obs, snap["player_obs"])
        if "rival_obs" in snap:
            self._restore_obs(self.rival_obs, snap["rival_obs"])
        self.ai_analysis_revealed = bool(snap.get("ai_analysis_revealed", False))
        self.last_dialogue = str(snap.get("last_dialogue", self.last_dialogue))
        raw_log = snap.get("log", [])
        if isinstance(raw_log, list) and raw_log:
            self.log = [
                InvestigationLogEntry(
                    turn=int(e.get("turn", 0)),
                    actor=str(e.get("actor", "system")),
                    action_type=str(e.get("action_type", "note")),
                    summary=str(e.get("summary", "")),
                    details=str(e.get("details", "")),
                )
                for e in raw_log
                if isinstance(e, dict)
            ]
