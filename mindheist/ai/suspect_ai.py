"""Adaptive AI Suspect response generator."""

from __future__ import annotations

from dataclasses import dataclass
import random

from mindheist.ai.difficulty import get_difficulty_profile
from mindheist.config import Difficulty, QuestionStyle
from mindheist.models import Evidence, StatementClaim, SuspectPrivateState, SuspectProfile


@dataclass
class SuspectReply:
    """Structured response from an AI suspect."""

    text: str
    revealed_claim: StatementClaim | None = None
    contradiction_triggered: bool = False
    evasive: bool = False
    secret_hinted: bool = False


class SuspectAI:
    """Generates consistent, adaptive, non-repetitive suspect responses."""

    def __init__(self, difficulty: Difficulty = Difficulty.MEDIUM, seed: int = 42) -> None:
        self.difficulty = difficulty
        self.profile = get_difficulty_profile(difficulty)
        self.rng = random.Random(seed)

    def respond_to_question(
        self,
        suspect: SuspectProfile,
        private: SuspectPrivateState,
        style: QuestionStyle,
        times_questioned: int,
        already_revealed_ids: set[str],
    ) -> SuspectReply:
        """Respond to Friendly, Press, or Confront questioning without repeating identical lines."""
        unrevealed = [c for c in private.claims if c.id not in already_revealed_ids]
        claim = unrevealed[0] if unrevealed else (private.claims[0] if private.claims else None)

        # First time asked on a topic -> state primary claim
        if claim and claim.id not in already_revealed_ids:
            prefix = self._tone_prefix(suspect, style, private.is_culprit)
            evasive = private.is_culprit and style == QuestionStyle.PRESS and self.rng.random() < self.profile.suspect_deflect_prob
            text = f"{prefix} \"{claim.claim_text}\""
            return SuspectReply(
                text=text,
                revealed_claim=claim,
                evasive=evasive,
            )

        # Subsequent questioning on already-revealed claims -> adapt!
        if style == QuestionStyle.PRESS and claim and claim.reveals_if_pressed:
            # Culprit at Hard difficulty resists longer before slipping
            if private.is_culprit and times_questioned < private.pressure_threshold and self.rng.random() < self.profile.suspect_evasion_skill:
                return SuspectReply(
                    text=f"{suspect.name} maintains composure: \"I already answered that. Show me actual evidence if you have any.\"",
                    evasive=True,
                )
            return SuspectReply(
                text=f"{suspect.name} shifts uncomfortably under pressure: \"{claim.reveals_if_pressed}\"",
                evasive=private.is_culprit or not private.secret_is_crime_related,
                secret_hinted=not private.secret_is_crime_related,
            )

        if style == QuestionStyle.FRIENDLY and private.knowledge_items:
            idx = min(times_questioned, len(private.knowledge_items) - 1)
            item = private.knowledge_items[idx]
            if not private.is_culprit:
                return SuspectReply(
                    text=f"{suspect.name} lowers their voice: \"If it helps, {item[0].lower() + item[1:]}\"",
                    evasive=False,
                )
            return SuspectReply(
                text=f"{suspect.name} smiles politely: \"I wish I knew more, Detective. Everyone seemed tense tonight.\"",
                evasive=True,
            )

        # Fallback varied response based on question count
        variants = [
            f"{suspect.name} sighs: \"My account hasn't changed—check the timeline yourself.\"",
            f"{suspect.name} frowns: \"You've asked me about this {times_questioned + 1} times. Look at the physical evidence.\"",
            f"{suspect.name} folds their arms: \"I have nothing further to add without new facts.\"",
        ]
        return SuspectReply(text=variants[times_questioned % len(variants)], evasive=private.is_culprit)

    def respond_to_evidence(
        self,
        suspect: SuspectProfile,
        private: SuspectPrivateState,
        evidence: Evidence,
        already_revealed_ids: set[str],
    ) -> SuspectReply:
        """React when the detective presents a specific piece of evidence."""
        # Check if evidence directly contradicts one of this suspect's claims
        matching_claim = None
        for c in private.claims:
            if c.id in evidence.contradicts_claim_ids or c.contradicted_by_evidence_id == evidence.id:
                matching_claim = c
                break

        if matching_claim:
            reaction = matching_claim.confront_reaction or f"Wait—that {evidence.name} doesn't prove what you think!"
            return SuspectReply(
                text=f"{suspect.name} reacts sharply to {evidence.name}: \"{reaction}\"",
                revealed_claim=matching_claim if matching_claim.id not in already_revealed_ids else None,
                contradiction_triggered=True,
                evasive=True,
            )

        if suspect.id in evidence.implicated_suspect_ids:
            if private.is_culprit:
                return SuspectReply(
                    text=f"{suspect.name} pauses carefully: \"{evidence.name} is circumstantial. Others had access too.\"",
                    evasive=True,
                )
            return SuspectReply(
                text=f"{suspect.name} looks startled: \"I can explain {evidence.name}—it's not related to the crime!\"",
                evasive=not private.secret_is_crime_related,
                secret_hinted=True,
            )

        if suspect.id in evidence.exonerated_suspect_ids:
            return SuspectReply(
                text=f"{suspect.name} nods firmly: \"{evidence.name} clears me completely. Focus on the real culprit.\"",
                evasive=False,
            )

        return SuspectReply(
            text=f"{suspect.name} glances at {evidence.name}: \"I don't see what that has to do with me.\"",
            evasive=False,
        )

    @staticmethod
    def _tone_prefix(suspect: SuspectProfile, style: QuestionStyle, is_culprit: bool) -> str:
        if style == QuestionStyle.FRIENDLY:
            return f"{suspect.name} speaks evenly:"
        if style == QuestionStyle.CONFRONT:
            return f"{suspect.name} narrows their eyes:" if is_culprit else f"{suspect.name} bristles:"
        return f"{suspect.name} answers cautiously:"
