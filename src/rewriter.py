"""Prompt rewriter P (Eq. 3, Appendix H).

The paper uses Qwen3.5-2B in non-thinking mode.  This deterministic rewriter
implements the same output contract: resolve references from history, carry
forward established subjects and environment, describe only the current action,
and leave camera motion unspecified unless explicitly requested.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

COLOR_WORDS = ("red", "green", "blue", "yellow", "orange", "purple")
SHAPE_WORDS = ("ball", "cube")
_SUBJECT_RE = re.compile(
    r"\b(?:(?:a|an|the)\s+)?(" + "|".join(COLOR_WORDS) + r")\s+(" + "|".join(SHAPE_WORDS) + r")\b",
    re.IGNORECASE,
)
_ENV_RE = re.compile(r"\b(?:in|on)\s+(a|an|the)\s+([a-z ]+?)(?:\.|,|$)", re.IGNORECASE)


@dataclass
class SubjectMemory:
    color: str
    shape: str
    appearance: str
    actions: list[str] = field(default_factory=list)

    @property
    def phrase(self) -> str:
        article = "an" if self.color[0] in "aeiou" else "a"
        return f"{article} {self.color} {self.shape}"


class PromptRewriter:
    def __init__(self):
        self.subjects: list[SubjectMemory] = []
        self.environment = "a plain white room"
        self.camera = "Unspecified."

    def _find_subject(self, color: str, shape: str) -> SubjectMemory | None:
        for subject in self.subjects:
            if subject.color == color and subject.shape == shape:
                return subject
        return None

    def _last_subject(self) -> SubjectMemory | None:
        return self.subjects[-1] if self.subjects else None

    def update(self, instruction: str) -> SubjectMemory | None:
        """Update memory from one user instruction; return the active subject."""
        matches = _SUBJECT_RE.findall(instruction)
        active: SubjectMemory | None = None
        for color, shape in matches:
            color, shape = color.lower(), shape.lower()
            subject = self._find_subject(color, shape)
            if subject is None:
                subject = SubjectMemory(color, shape, f"{color} {shape}")
                self.subjects.append(subject)
            active = subject
        if active is None:
            active = self._last_subject()
        if active is not None:
            active.actions.append(instruction.strip().rstrip("."))
        env = _ENV_RE.search(instruction)
        if env:
            self.environment = f"{env.group(1)} {env.group(2).strip()}"
        cam = re.search(r"\bcamera\s+(?:moves|pans|zooms|tracks)\s+([^.,]+)", instruction, re.IGNORECASE)
        if cam:
            self.camera = cam.group(1).strip().capitalize() + "."
        return active

    def rewrite(self, history: list[str], current: str) -> str:
        """Return a self-contained structured caption for the current instruction."""
        # Replay history only for reference/appearance memory.
        for instruction in history:
            self.update(instruction)
        active = self.update(current)

        lines = [f"[Overall] {current.strip().rstrip('.')}."]
        for k, subject in enumerate(self.subjects, start=1):
            action = subject.actions[-1] if subject.actions else "remains in the scene"
            lines.append(f"[Subject {k}] {subject.phrase}, {subject.appearance}. {action}.")
        if not self.subjects:
            lines.append("[Subject 1] The active subject remains in the scene.")
        lines.append(f"[Environment] {self.environment}.")
        lines.append(f"[Camera] {self.camera}")
        return " ".join(lines)

    def reset(self) -> None:
        self.subjects.clear()
        self.environment = "a plain white room"
        self.camera = "Unspecified."
