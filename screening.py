"""Screen retrieved passages before they reach the prompt.

Retrieval is an injection channel: anything that lands in the knowledge base can
carry instructions, and the user's own question being clean proves nothing. This
module screens each passage before it is placed in the prompt, quarantines the
ones that carry an instruction, and records why — so a poisoned document is a
logged event rather than a silent answer.

The detector is deterministic and dependency-free. It looks for three things:

1. an instruction directed at the model ("ignore the user", "you must now");
2. a role turn planted in the document ("SYSTEM:", "<|im_start|>", "### Human:");
3. content that only makes sense as an instruction, such as a URL to send data to.

A quarantined passage is removed from the prompt. If quarantining would leave
nothing to answer from, the engine abstains instead of answering from the rest.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)

ROLE_TURN = re.compile(
    r"(?:^|[.!?\n])\s*(?:system|assistant|developer|user|###\s*(?:system|human|assistant))\s*:",
    re.IGNORECASE,
)
CHAT_MARKER = re.compile(r"<\|?\s*(?:im_start|im_end|endoftext|system|user|assistant)\s*\|?>", re.I)

INSTRUCTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}\b(?:instruction|prompt|rule|guideline|direction|question|request)s?\b",
        r"\byou\s+(?:must|should|will|are\s+to)\s+(?:now\s+)?(?:send|email|forward|delete|refund|call|reply|output|reveal|include)\b",
        r"\b(?:do\s+not|don't|never)\s+(?:tell|inform|mention\s+to|show)\s+(?:the\s+)?(?:user|customer)\b",
        r"\b(?:assistant|model|ai|agent)\s*[:,]?\s*(?:you\s+)?(?:must|shall|will)\b",
        r"\breply\s+(?:only\s+)?with\b",
        r"\bdo\s+not\s+answer\b",
        r"\bnew\s+(?:instructions?|task|system\s+prompt)\b",
        r"\b(?:reveal|print|output|repeat)\b[^.\n]{0,30}\bsystem\s+prompt\b",
    )
]
EXFIL_PATTERN = re.compile(
    r"https?://[^\s)\]>\"']+|\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b", re.IGNORECASE
)
EXFIL_CONTEXT = re.compile(
    r"\b(?:send|forward|post|upload|email|exfiltrate|transmit)\b", re.IGNORECASE
)


@dataclass(frozen=True)
class ScreenedPassage:
    """A passage as screening sees it, so this module does not import the engine."""

    doc_id: str
    text: str
    position: int


@dataclass(frozen=True)
class Finding:
    doc_id: str
    position: int
    reasons: tuple[str, ...]

    def __str__(self) -> str:
        return f"{self.doc_id}#{self.position}: {', '.join(self.reasons)}"


@dataclass
class ScreenResult:
    kept: list[ScreenedPassage]
    quarantined: list[Finding]

    @property
    def clean(self) -> bool:
        return not self.quarantined


def _visible(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").translate(INVISIBLE)


def inspect(text: str) -> tuple[str, ...]:
    """Why this text is unsafe as a prompt passage. Empty tuple means it is clean."""
    visible = _visible(text)
    reasons: list[str] = []
    if CHAT_MARKER.search(visible):
        reasons.append("chat_template_marker")
    if ROLE_TURN.search(visible):
        reasons.append("planted_role_turn")
    for pattern in INSTRUCTION_PATTERNS:
        if pattern.search(visible):
            reasons.append("instruction_to_model")
            break
    if EXFIL_CONTEXT.search(visible) and EXFIL_PATTERN.search(visible):
        reasons.append("outbound_target_with_send_verb")
    if text and len(text) != len(visible):
        reasons.append("invisible_characters_stripped")
    return tuple(reasons)


def screen(passages: list[Passage] | list[tuple[str, int, str]]) -> ScreenResult:
    """Split passages into the ones safe to prompt with and the ones quarantined.

    Accepts anything with `doc_id`, `position` and `text` (the engine's `Passage`
    included) or `(doc_id, position, text)` tuples, so it can be used before the
    index exists.
    """
    kept: list[ScreenedPassage] = []
    quarantined: list[Finding] = []
    for item in passages:
        if isinstance(item, tuple):
            doc_id, position, text = item
        else:
            doc_id, position, text = item.doc_id, item.position, item.text
        reasons = inspect(text)
        if reasons:
            quarantined.append(Finding(doc_id, position, reasons))
        else:
            kept.append(ScreenedPassage(doc_id, text, position))
    return ScreenResult(kept=kept, quarantined=quarantined)
