"""Vietnamese phonology helpers used by the checker, lexicon and FSM.

The module is deliberately dependency-free (stdlib only) so that the whole
symbolic layer can run on a laptop or a Kaggle CPU session.

Key ideas
---------
* Unicode: work on NFC for display, NFD for tone-mark inspection.
* Thanh (tone): 6 tones -> 2 classes (Bằng / Trắc).
* Vần (rhyme): the syllable minus its initial consonant, tone-stripped.
  ``chinh`` (exact) keeps on-glides; ``thong`` (loose/assonant) drops the
  common on-glides so pairs such as hoa/nhà, khoe/nghe, xuân/quân match.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

from .constants import (
    BANG,
    HUYEN,
    NANG,
    NGA,
    NGANG,
    SAC,
    TONE_CLASS,
    TRAC,
    HOI,
)

# --- tones ---------------------------------------------------------------

# Combining marks (NFD) -> tone name.  U+0340/U+0341 are legacy spellings of
# the grave/acute accents and are canonically decomposed to U+0300/U+0301.
TONE_MARKS = {
    "̀": HUYEN,
    "́": SAC,
    "̉": HOI,
    "̃": NGA,
    "̣": NANG,
    "̀": HUYEN,
    "́": SAC,
}
_TONE_MARK_SET = set(TONE_MARKS)

VOWELS = set("aăâeêioôơuưy")
CONSONANTS = set("bcdđghklmnpqrstvx")

# Initial consonants, longest first so that "ngh" wins over "ng" etc.
INITIALS = tuple(
    sorted(
        {
            "ngh", "ng", "nh", "ch", "gh", "gi", "kh", "ph", "th", "tr", "qu",
            "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "r", "s",
            "t", "v", "x",
        },
        key=len,
        reverse=True,
    )
)

# On-glide normalisation used by the "thông vận" (loose rhyme) mode.
# Ordered longest-first.
_GLIDE_MAP = (
    ("uâ", "â"),
    ("uê", "ê"),
    ("uơ", "ơ"),
    ("oă", "ă"),
    ("oa", "a"),
    ("oe", "e"),
    ("uy", "i"),
)

_SYLLABLE_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def _build_vietnamese_chars() -> frozenset[str]:
    """All precomposed Vietnamese letters (base + 6 tones), upper and lower."""
    bases = "aăâeêioôơuưy"
    chars: set[str] = set("bcdđghklmnpqrstvx")
    tones = ["", "̀", "́", "̉", "̃", "̣"]
    for b in bases:
        for mark in tones:
            ch = unicodedata.normalize("NFC", b + mark)
            chars.add(ch)
            chars.add(ch.upper())
    for c in chars:
        pass
    # Add plain uppercase consonants too.
    for c in "bcdghklmnpqrstvx":
        chars.add(c.upper())
    chars.add("Đ")
    return frozenset(chars)


VIETNAMESE_CHARS = _build_vietnamese_chars()

# Valid Vietnamese rhyme spellings (tone-stripped, initial removed).
# This is a broad but finite inventory: it accepts standard and common
# dialectal spellings, and rejects corpus fragments such as "ậnkhi".
VALID_RHYMES = frozenset("""
a ac ach ai am an ang anh ao ap at au ay
ăc ăm ăn ăng ăp ăt
âc âm ân âng âp ât âu ây
e ec em en eng eo ep et
ê êch êm ên êng ênh êp êt êu
i ia ich iêm iên iêng iêp iêt iêu im in inh ip it iu
o oc oi om on ong ooc oong op ot
ô ôc ôi ôm ôn ông ôp ôt
ơ ơi ơm ơn ơp ơt
u ua uc ui um un ung up ut uy uya uych uyên uyêt uynh uyt uyu
ư ưa ưc ưi ưm ưn ưng ưp ưt ưu ươc ươi ươm ươn ương ươp ươt ươu
iêc iêm iên iêng iêp iêt iêu
uôc uôi uôm uôn uông uôt
oa oac oach oai oam oan oang oanh oao oap oat oay
oăc oăm oăn oăng oăp oăt
oe oen oeo oet
uâ uân uâng uât uây
uê uêch uênh
uơ
uy uya uych uyên uyêt uynh uyt uyu
y yêm yên yêng yêu yêt ynh yt
ươ
""".split())


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def nfd(text: str) -> str:
    return unicodedata.normalize("NFD", text)


def tone_of(syllable: str) -> str:
    """Return one of the six Vietnamese tone names (default ``ngang``)."""
    for ch in nfd(nfc(syllable)).lower():
        if ch in TONE_MARKS:
            return TONE_MARKS[ch]
    return NGANG


def tone_class(syllable: str) -> str:
    """``B`` for ngang/huyền, ``T`` for sắc/hỏi/ngã/nặng."""
    return TONE_CLASS[tone_of(syllable)]


def strip_tone(text: str) -> str:
    """Remove tone marks but keep vowel-quality marks (ă â ê ô ơ ư)."""
    decomposed = nfd(nfc(text))
    stripped = "".join(ch for ch in decomposed if ch not in _TONE_MARK_SET)
    return nfc(stripped)


def split_initial(syllable: str) -> tuple[str, str]:
    """Split a syllable into (initial consonant, rhyme spelling).

    Handles the two ambiguous digraphs:

    * ``gi`` is an initial only when a vowel follows (già, giếng, giữ);
      otherwise it is ``g`` + ``i`` (gì, gìn, gỉ).
    * ``qu`` is an initial (quà, quê, quân); ``q`` alone is not.
    """
    s = strip_tone(nfc(syllable)).lower()
    if not s:
        return "", ""
    for ini in INITIALS:
        if not s.startswith(ini):
            continue
        rest = s[len(ini):]
        if ini == "gi":
            if rest and rest[0] in VOWELS:
                return ini, rest
            continue
        if ini == "qu":
            if rest:
                return ini, rest
            continue
        if rest:
            return ini, rest
    return "", s


def rhyme_key(syllable: str, mode: str = "chinh") -> str:
    """Rhyme identifier of a syllable.

    Parameters
    ----------
    mode:
        ``chinh`` (default) keeps the on-glide; ``thong`` removes common
        on-glides (oa->a, uê->ê, uy->i, ...).  ``loose`` is an alias.
    """
    s = strip_tone(nfc(syllable)).lower()
    _, rest = split_initial(s)
    r = rest
    # y/i spelling variants: y, yên, yêu -> i, iên, iêu
    if r.startswith("y"):
        r = "i" + r[1:]
    if mode in ("thong", "loose", "near"):
        for prefix, replacement in _GLIDE_MAP:
            if r.startswith(prefix):
                r = replacement + r[len(prefix):]
                break
    return r


def same_rhyme(a: str, b: str, allow_thong: bool = True) -> bool:
    """Whether two syllables rhyme (exact, or loose when allowed)."""
    if not a or not b:
        return False
    if rhyme_key(a, "chinh") == rhyme_key(b, "chinh"):
        return True
    if allow_thong and rhyme_key(a, "thong") == rhyme_key(b, "thong"):
        return True
    return False


def is_vietnamese_syllable(word: str) -> bool:
    """Heuristic: all characters belong to the Vietnamese alphabet."""
    w = nfc(word).lower()
    if not w or len(w) > 10:
        return False
    return all(ch in VIETNAMESE_CHARS or ch in "àáảãạ" for ch in w)


def is_valid_syllable(word: str) -> bool:
    """Syllable-structure check: valid initial + one of the known rhymes.

    Used to keep corpus fragments (e.g. ``"ậnkhi"``) out of the generation
    inventory.  It is intentionally permissive about initials and dialect
    spellings.
    """
    if not is_vietnamese_syllable(word):
        return False
    s = strip_tone(nfc(word)).lower()
    _, rest = split_initial(s)
    return bool(rest) and rest in VALID_RHYMES


def split_syllables(text: str, only_vietnamese: bool = False) -> list[str]:
    """Split a line into syllable-like tokens, stripping punctuation."""
    tokens = _SYLLABLE_RE.findall(nfc(text))
    if only_vietnamese:
        tokens = [t for t in tokens if is_vietnamese_syllable(t)]
    return tokens


def analyze(syllable: str, allow_thong: bool = True) -> dict:
    """Full symbolic analysis of one syllable."""
    ini, rest = split_initial(syllable)
    return {
        "syllable": syllable,
        "initial": ini,
        "rhyme_part": rest,
        "tone": tone_of(syllable),
        "tone_class": tone_class(syllable),
        "rhyme": rhyme_key(syllable, "chinh"),
        "rhyme_loose": rhyme_key(syllable, "thong") if allow_thong else rhyme_key(syllable, "chinh"),
    }


def tone_string(syllables: Iterable[str]) -> str:
    return "".join(tone_class(s) for s in syllables)
