"""Vietnamese Đường luật poetry generation with FSM-constrained decoding."""
from __future__ import annotations

__version__ = "0.1.0"

from .checker import check_poem
from .constants import BAT_CU, TU_TUYET
from .lexicon import RhymeLexicon, build_lexicon
from .linguistics import analyze, rhyme_key, tone_class
from .schema import CheckError, CheckResult, Poem

__all__ = [
    "check_poem",
    "BAT_CU",
    "TU_TUYET",
    "RhymeLexicon",
    "build_lexicon",
    "analyze",
    "rhyme_key",
    "tone_class",
    "CheckError",
    "CheckResult",
    "Poem",
]
