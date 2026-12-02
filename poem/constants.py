"""Shared constants and paths for the Vietnamese Đường luật project."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
DUONG_LUAT = DATA / "duong_luat"
LEXICON = DATA / "lexicon"
GOLD_SET = DATA / "gold_set"
TOKEN_MAPPING = DATA / "token_mapping"
PROMPTS = DATA / "prompts"
OUTPUTS = ROOT / "outputs"

RAW_CSV = RAW / "poems_dataset.csv"

# Internal genre ids.  Keep them short and ASCII so they are safe in filenames.
TU_TUYET = "that_ngon_tu_tuyet"
BAT_CU = "that_ngon_bat_cu"
GENRES = (TU_TUYET, BAT_CU)
GENRE_LINES = {TU_TUYET: 4, BAT_CU: 8}
GENRE_LABEL = {TU_TUYET: "thất ngôn tứ tuyệt", BAT_CU: "thất ngôn bát cú"}
GENRE_TO_ID = {v: k for k, v in GENRE_LABEL.items()}
ID_TO_GENRE = {k: v for k, v in GENRE_LABEL.items()}

SYLLABLES_PER_LINE = 7

# Tone classes.
BANG = "B"
TRAC = "T"
OPPOSITE = {BANG: TRAC, TRAC: BANG}

# Six Vietnamese tones.
NGANG = "ngang"
HUYEN = "huyen"
SAC = "sac"
HOI = "hoi"
NGA = "nga"
NANG = "nang"
TONES = (NGANG, HUYEN, SAC, HOI, NGA, NANG)
TONE_CLASS = {
    NGANG: BANG,
    HUYEN: BANG,
    SAC: TRAC,
    HOI: TRAC,
    NGA: TRAC,
    NANG: TRAC,
}

# Default project knobs from the A-1M-Final plan.
DEFAULT_SEED = 20241202
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
MAX_RETRIES = 2
BEST_OF_N = 2
PASS_SCORE = 1.0
MODEL_NAME = "vinai/PhoGPT-4B-Chat"
FALLBACK_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
