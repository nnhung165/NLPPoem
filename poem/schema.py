"""Dataclasses shared by the data, checker, FSM and evaluation layers."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .constants import SYLLABLES_PER_LINE
from .linguistics import analyze, tone_class


@dataclass
class Poem:
    id: str
    lines: list[list[str]]
    genre: str
    title: str = ""
    specific_genre: str = ""
    author: str = ""
    period: str = ""
    source_index: int = -1
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_lines(self) -> int:
        return len(self.lines)

    @property
    def valid_shape(self) -> bool:
        return (
            self.n_lines in (4, 8)
            and all(len(line) == SYLLABLES_PER_LINE for line in self.lines)
        )

    def text(self) -> str:
        return "\n".join(" ".join(line) for line in self.lines)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["text"] = self.text()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Poem":
        return cls(
            id=d.get("id", ""),
            lines=[list(line) for line in d.get("lines", [])],
            genre=d.get("genre", ""),
            title=d.get("title", ""),
            specific_genre=d.get("specific_genre", ""),
            author=d.get("author", ""),
            period=d.get("period", ""),
            source_index=int(d.get("source_index", -1)),
            meta=d.get("meta", {}) or {},
        )

    @classmethod
    def from_text(cls, text: str, genre: str = "", poem_id: str = "") -> "Poem":
        from .linguistics import split_syllables

        lines = []
        for raw in text.replace("\r", "").split("\n"):
            syl = split_syllables(raw)
            if syl:
                lines.append(syl)
        return cls(id=poem_id, lines=lines, genre=genre)


@dataclass
class CheckError:
    line: int          # 0-based line index
    syllable: int      # 0-based syllable index, -1 for a line-level problem
    type: str          # tone | rhyme | rhyme_tone | niem | structure | syllable_count
    expected: str
    actual: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def position(self) -> tuple[int, int]:
        return self.line, self.syllable


@dataclass
class CheckResult:
    passed: bool
    score: float
    errors: list[CheckError]
    genre: str
    n_lines: int
    luat: str = "B"
    line1_rhymes: bool = True
    rhyme_class: str = ""
    expected_pattern: list[dict] = field(default_factory=list)
    analysis: list[list[dict]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def error_positions(self) -> set[tuple[int, int]]:
        # Include line-level errors (syllable == -1), which is how structural
        # corruptions such as a dropped syllable are labelled in the gold set.
        return {e.position for e in self.errors}

    def counts_by_type(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.errors:
            out[e.type] = out.get(e.type, 0) + 1
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        d["errors"] = [e.to_dict() for e in self.errors]
        return d

    def summary(self) -> str:
        if self.passed:
            return f"PASS  score={self.score:.3f}  luật={self.luat}  {self.n_lines} câu"
        lines = [
            f"FAIL  score={self.score:.3f}  luật={self.luat}  lỗi={len(self.errors)}"
        ]
        for e in self.errors[:12]:
            where = f"câu {e.line + 1}"
            if e.syllable >= 0:
                where += f", tiếng {e.syllable + 1}"
            lines.append(f"  - [{e.type}] {where}: {e.message}")
        if len(self.errors) > 12:
            lines.append(f"  ... (+{len(self.errors) - 12} lỗi)")
        return "\n".join(lines)


def analyze_poem_lines(lines: list[list[str]], allow_thong: bool = True) -> list[list[dict]]:
    """Per-syllable analysis table used by the demo and the checker output."""
    return [[analyze(s, allow_thong=allow_thong) for s in line] for line in lines]


def tone_grid(lines: list[list[str]]) -> list[str]:
    return ["".join(tone_class(s) for s in line) for line in lines]
