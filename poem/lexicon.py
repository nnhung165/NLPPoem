"""Khối 0 — lexicons of tones and rhymes built from the filtered corpus.

Runtime consumers:

* the checker uses tone/rhyme functions directly (stdlib), so it also works
  for syllables that never appeared in the corpus;
* the FSM / constraint engine uses :class:`RhymeLexicon` to enumerate valid
  syllables for a (tone, rhyme-class) request.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .constants import BANG, LEXICON, TONE_CLASS, TRAC
from .linguistics import (
    is_valid_syllable,
    rhyme_key,
    same_rhyme,
    tone_class,
    tone_of,
)
from .schema import Poem

# The glide table is defined in linguistics; re-export a readable copy for the
# generated JSON artifact.
GLIDE_MAP = [
    ["uâ", "â"],
    ["uê", "ê"],
    ["uơ", "ơ"],
    ["oă", "ă"],
    ["oa", "a"],
    ["oe", "e"],
    ["uy", "i"],
]


@dataclass
class RhymeLexicon:
    """Syllable inventory grouped by tone and rhyme class."""

    syllables: dict[str, dict] = field(default_factory=dict)
    classes_chinh: dict[str, list[str]] = field(default_factory=dict)
    classes_thong: dict[str, list[str]] = field(default_factory=dict)
    allow_thong: bool = True
    stats: dict = field(default_factory=dict)

    # -- lookup ---------------------------------------------------------
    def class_of(self, syllable: str) -> str:
        return rhyme_key(syllable, "thong" if self.allow_thong else "chinh")

    def info(self, syllable: str) -> dict | None:
        return self.syllables.get(syllable.lower())

    def same(self, a: str, b: str) -> bool:
        return same_rhyme(a, b, allow_thong=self.allow_thong)

    def candidates(
        self,
        tone: str | None = None,
        rhyme_class: str | None = None,
        min_count: int = 1,
        limit: int | None = None,
    ) -> list[str]:
        """All known syllables matching a tone class and/or rhyme class."""
        if rhyme_class is not None:
            table = self.classes_thong if self.allow_thong else self.classes_chinh
            pool = table.get(rhyme_class, [])
        else:
            pool = self.syllables.keys()
        out = []
        for syl in pool:
            info = self.syllables.get(syl)
            if info is None or info["count"] < min_count:
                continue
            if tone is not None and info["tone_class"] != tone:
                continue
            out.append(syl)
        out.sort(key=lambda s: (-self.syllables[s]["count"], s))
        return out[:limit] if limit else out

    def candidates_for_rhyme(
        self, rhyme_class: str | None, tone: str = BANG, min_count: int = 1
    ) -> list[str]:
        return self.candidates(tone=tone, rhyme_class=rhyme_class, min_count=min_count)

    # -- persistence ----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "version": 1,
            "allow_thong": self.allow_thong,
            "glide_map": GLIDE_MAP,
            "syllables": self.syllables,
            "classes_chinh": self.classes_chinh,
            "classes_thong": self.classes_thong,
            "stats": self.stats,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RhymeLexicon":
        return cls(
            syllables=d.get("syllables", {}),
            classes_chinh=d.get("classes_chinh", {}),
            classes_thong=d.get("classes_thong", {}),
            allow_thong=bool(d.get("allow_thong", True)),
            stats=d.get("stats", {}),
        )

    def save(self, path: Path = LEXICON / "lexicon.json") -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: Path = LEXICON / "lexicon.json") -> "RhymeLexicon":
        path = Path(path)
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(d)

    # -- convenience ----------------------------------------------------
    def rhyme_classes(self) -> list[str]:
        table = self.classes_thong if self.allow_thong else self.classes_chinh
        return sorted(table.keys(), key=lambda k: (-len(table[k]), k))

    def coverage_report(self) -> dict:
        return dict(self.stats)


def build_lexicon(
    poems: Iterable[Poem],
    allow_thong: bool = True,
    min_count: int = 1,
) -> RhymeLexicon:
    """Count syllables and group them by tone and rhyme class."""
    counts: Counter[str] = Counter()
    for poem in poems:
        for line in poem.lines:
            for syl in line:
                counts[syl.lower()] += 1

    syllables: dict[str, dict] = {}
    classes_chinh: dict[str, list[str]] = defaultdict(list)
    classes_thong: dict[str, list[str]] = defaultdict(list)

    rejected = 0
    for syl, count in counts.items():
        if count < min_count:
            continue
        if not is_valid_syllable(syl):
            rejected += 1
            continue
        rc = rhyme_key(syl, "chinh")
        rt = rhyme_key(syl, "thong")
        info = {
            "count": count,
            "tone": tone_of(syl),
            "tone_class": tone_class(syl),
            "rhyme": rc,
            "rhyme_loose": rt,
        }
        syllables[syl] = info
        classes_chinh[rc].append(syl)
        classes_thong[rt].append(syl)

    def finish(table: dict[str, list[str]]) -> dict[str, list[str]]:
        return {
            key: sorted(vals, key=lambda s: (-syllables[s]["count"], s))
            for key, vals in sorted(table.items())
        }

    classes_chinh_d = finish(classes_chinh)
    classes_thong_d = finish(classes_thong)

    by_tone = Counter(v["tone_class"] for v in syllables.values())
    stats = {
        "unique_syllables": len(syllables),
        "total_tokens": sum(counts.values()),
        "rejected_non_vietnamese": rejected,
        "min_count": min_count,
        "by_tone_class": dict(by_tone),
        "unique_rhymes_chinh": len(classes_chinh_d),
        "unique_rhymes_thong": len(classes_thong_d),
        "top_rhymes_thong": [
            {"rhyme": k, "n_syllables": len(v)}
            for k, v in sorted(
                classes_thong_d.items(), key=lambda kv: -len(kv[1])
            )[:20]
        ],
    }
    return RhymeLexicon(
        syllables=syllables,
        classes_chinh=classes_chinh_d,
        classes_thong=classes_thong_d,
        allow_thong=allow_thong,
        stats=stats,
    )


def write_artifacts(lexicon: RhymeLexicon, out_dir: Path = LEXICON) -> dict[str, str]:
    """Write the three JSON deliverables named in the plan."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    thanh = {
        "tone_classes": {"ngang": BANG, "huyen": BANG,
                         "sac": TRAC, "hoi": TRAC, "nga": TRAC, "nang": TRAC},
        "syllables": {s: v["tone_class"] for s, v in lexicon.syllables.items()},
        "stats": {"n_syllables": len(lexicon.syllables)},
    }
    p = out_dir / "thanh.json"
    p.write_text(json.dumps(thanh, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["thanh"] = str(p)

    for mode, table in (
        ("chinh", lexicon.classes_chinh),
        ("thong", lexicon.classes_thong),
    ):
        doc = {
            "mode": mode,
            "glide_map": GLIDE_MAP if mode == "thong" else [],
            "classes": {k: sorted(set(v)) for k, v in table.items()},
            "n_classes": len(table),
        }
        p = out_dir / f"van_{mode}.json"
        p.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        paths[f"van_{mode}"] = str(p)

    paths["lexicon"] = str(lexicon.save(out_dir / "lexicon.json"))
    return paths
