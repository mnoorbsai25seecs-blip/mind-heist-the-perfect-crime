"""Strategic, context-aware AI Suspect response generator."""

from __future__ import annotations

from dataclasses import dataclass
import random

from mindheist.ai.difficulty import get_difficulty_profile
from mindheist.config import Difficulty, QuestionStyle
from mindheist.models import Evidence, StatementClaim, SuspectPrivateState, SuspectProfile

STRATEGIES = (
    "cooperative",
    "defensive",
    "evasive",
    "manipulative",
    "nervous",
    "overconfident",
    "protective",
    "secretive",
    "truthful_suspicious",
    "deceptive_confronted",
)


@dataclass
class SuspectReply:
    """Structured response from an AI suspect."""

    text: str
    strategy_used: str = "cooperative"
    revealed_claim: StatementClaim | None = None
    contradiction_triggered: bool = False
    evasive: bool = False
    secret_hinted: bool = False


class SuspectAI:
    """Generates consistent, strategic, context-sensitive suspect responses."""

    def __init__(self, difficulty: Difficulty = Difficulty.MEDIUM, seed: int = 42) -> None:
        self.difficulty = difficulty
        self.profile = get_difficulty_profile(difficulty)
        self.rng = random.Random(seed)

    @staticmethod
    def infer_strategy(suspect: SuspectProfile, private: SuspectPrivateState) -> str:
        p = suspect.personality.lower()
        for st in STRATEGIES:
            if f"[{st}]" in p:
                return st
        if private.is_culprit:
            if "calculating" in p or "eloquent" in p:
                return "overconfident"
            if "arrogant" in p or "sharp" in p:
                return "deceptive_confronted"
            return "manipulative"
        if "nervous" in p or "anxious" in p:
            return "truthful_suspicious" if private.secret else "nervous"
        if "evasive" in p or "sarcastic" in p:
            return "evasive"
        if "protective" in p:
            return "protective"
        if "defensive" in p or "gruff" in p:
            return "defensive"
        return "cooperative"

    def respond_to_question(
        self,
        suspect: SuspectProfile,
        private: SuspectPrivateState,
        style: QuestionStyle,
        times_questioned: int,
        already_revealed_ids: set[str],
    ) -> SuspectReply:
        """Respond to questioning based on strategy, guilt, secrets, and interaction history."""
        strategy = self.infer_strategy(suspect, private)
        unrevealed = [c for c in private.claims if c.id not in already_revealed_ids]
        claim = unrevealed[0] if unrevealed else (private.claims[0] if private.claims else None)

        # First time a claim is uncovered
        if claim and claim.id not in already_revealed_ids:
            prefix = self._tone_prefix(suspect, style, strategy, private.is_culprit)
            evasive = (
                strategy in ("evasive", "secretive", "manipulative")
                or (private.is_culprit and style == QuestionStyle.PRESS and self.rng.random() < self.profile.suspect_deflect_prob)
            )
            return SuspectReply(
                text=f"{prefix} \"{claim.claim_text}\"",
                strategy_used=strategy,
                revealed_claim=claim,
                evasive=evasive,
            )

        # Follow-up questioning adapts to strategy + style + history
        if style == QuestionStyle.PRESS and claim and claim.reveals_if_pressed:
            if private.is_culprit and times_questioned < private.pressure_threshold and self.rng.random() < self.profile.suspect_evasion_skill:
                if strategy == "overconfident":
                    msg = f"{suspect.name} smiles coolly: \"Speculation isn't proof, Detective. Bring hard evidence.\""
                elif strategy == "manipulative":
                    msg = f"{suspect.name} tilts their head: \"Are you sure you aren't overlooking someone with a clearer grudge?\""
                else:
                    msg = f"{suspect.name} stays composed: \"I already answered that. Check the logs.\""
                return SuspectReply(text=msg, strategy_used=strategy, evasive=True)

            return SuspectReply(
                text=f"{suspect.name} ({strategy}) relents slightly: \"{claim.reveals_if_pressed}\"",
                strategy_used=strategy,
                evasive=private.is_culprit or not private.secret_is_crime_related,
                secret_hinted=not private.secret_is_crime_related,
            )

        if style == QuestionStyle.FRIENDLY and private.knowledge_items:
            idx = min(times_questioned, len(private.knowledge_items) - 1)
            item = private.knowledge_items[idx]
            if not private.is_culprit and strategy in ("cooperative", "nervous", "truthful_suspicious"):
                return SuspectReply(
                    text=f"{suspect.name} speaks candidly: \"To be honest, {item[0].lower() + item[1:]}\"",
                    strategy_used=strategy,
                    evasive=False,
                )
            if strategy == "protective" and suspect.relationships:
                ally_note = next(iter(suspect.relationships.values()))
                return SuspectReply(
                    text=f"{suspect.name} hesitates: \"I'd rather not drag colleagues into this—{ally_note.lower()}.\"",
                    strategy_used=strategy,
                    evasive=True,
                )
            return SuspectReply(
                text=f"{suspect.name} replies smoothly: \"Everyone seemed tense, Detective, nothing unusual.\"",
                strategy_used=strategy,
                evasive=private.is_culprit,
            )

        variants = [
            f"{suspect.name} sighs: \"My timeline hasn't changed—verify it against the physical records.\"",
            f"{suspect.name} frowns: \"Asking {times_questioned + 1} times won't alter the facts.\"",
            f"{suspect.name} folds their arms: \"I've shared what I know. Look at the actual evidence.\"",
        ]
        return SuspectReply(
            text=variants[times_questioned % len(variants)],
            strategy_used=strategy,
            evasive=private.is_culprit or strategy in ("evasive", "secretive"),
        )

    def respond_to_evidence(
        self,
        suspect: SuspectProfile,
        private: SuspectPrivateState,
        evidence: Evidence,
        already_revealed_ids: set[str],
    ) -> SuspectReply:
        """React strategically when confronted with specific evidence."""
        strategy = self.infer_strategy(suspect, private)
        matching_claim = None
        for c in private.claims:
            if c.id in evidence.contradicts_claim_ids or c.contradicted_by_evidence_id == evidence.id:
                matching_claim = c
                break

        if matching_claim:
            reaction = matching_claim.confront_reaction or f"That {evidence.name} doesn't prove what you think!"
            return SuspectReply(
                text=f"{suspect.name} reacts to {evidence.name}: \"{reaction}\"",
                strategy_used=strategy,
                revealed_claim=matching_claim if matching_claim.id not in already_revealed_ids else None,
                contradiction_triggered=True,
                evasive=True,
            )

        if suspect.id in evidence.implicated_suspect_ids:
            if private.is_culprit:
                return SuspectReply(
                    text=f"{suspect.name} ({strategy}) counters: \"{evidence.name} is circumstantial—others had access.\"",
                    strategy_used=strategy,
                    evasive=True,
                )
            return SuspectReply(
                text=f"{suspect.name} looks startled: \"Wait—{evidence.name} touches a personal matter, not the crime!\"",
                strategy_used=strategy,
                evasive=not private.secret_is_crime_related,
                secret_hinted=True,
            )

        if suspect.id in evidence.exonerated_suspect_ids:
            return SuspectReply(
                text=f"{suspect.name} nods firmly: \"{evidence.name} clears me completely.\"",
                strategy_used=strategy,
                evasive=False,
            )

        return SuspectReply(
            text=f"{suspect.name} glances at {evidence.name}: \"I don't see how that connects to me.\"",
            strategy_used=strategy,
            evasive=False,
        )

    @staticmethod
    def _tone_prefix(suspect: SuspectProfile, style: QuestionStyle, strategy: str, is_culprit: bool) -> str:
        if style == QuestionStyle.FRIENDLY:
            return f"{suspect.name} ({strategy}) responds evenly:"
        if style == QuestionStyle.CONFRONT:
            return f"{suspect.name} narrows their eyes:" if is_culprit else f"{suspect.name} bristles:"
        return f"{suspect.name} answers carefully:"
