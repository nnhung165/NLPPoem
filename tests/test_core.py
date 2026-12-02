"""Unit tests for the symbolic layer (stdlib unittest; no GPU/model needed).

Run:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import unittest

from poem.checker import check_poem
from poem.constants import BANG, BAT_CU, TRAC, TU_TUYET
from poem.data_pipeline import classify_row, clean_content
from poem.fsm import PoemFSM, SyllableTokenFSM
from poem.lexicon import RhymeLexicon, build_lexicon
from poem.linguistics import (
    is_valid_syllable,
    rhyme_key,
    same_rhyme,
    split_initial,
    strip_tone,
    tone_class,
    tone_of,
)
from poem.rules import build_pattern, rhyme_line_indices, tone_sequence
from poem.schema import Poem
from poem.token_mapping import TokenMap


BANH_TROI = """Thân em vừa trắng lại vừa tròn
Bảy nổi ba chìm với nước non
Rắn nát mặc dầu tay kẻ nặn
Mà em vẫn giữ tấm lòng son"""

DEO_NGANG = """Bước tới Đèo Ngang bóng xế tà
Cỏ cây chen đá lá chen hoa
Lom khom dưới núi tiều vài chú
Lác đác bên sông chợ mấy nhà
Nhớ nước đau lòng con quốc quốc
Thương nhà mỏi miệng cái gia gia
Dừng chân đứng lại trời non nước
Một mảnh tình riêng ta với ta"""


class TestLinguistics(unittest.TestCase):
    def test_six_tones(self):
        cases = {
            "ma": "ngang", "mà": "huyen", "má": "sac",
            "mả": "hoi", "mã": "nga", "mạ": "nang",
        }
        for word, tone in cases.items():
            self.assertEqual(tone_of(word), tone, word)
        self.assertEqual(tone_class("ma"), BANG)
        self.assertEqual(tone_class("mà"), BANG)
        for w in ("má", "mả", "mã", "mạ"):
            self.assertEqual(tone_class(w), TRAC)

    def test_strip_tone_keeps_vowel_quality(self):
        self.assertEqual(strip_tone("nghĩa"), "nghia")
        self.assertEqual(strip_tone("thuỷ"), "thuy")
        self.assertEqual(strip_tone("quân"), "quân")

    def test_initial_splitting(self):
        self.assertEqual(split_initial("già"), ("gi", "a"))
        self.assertEqual(split_initial("giếng"), ("gi", "êng"))
        self.assertEqual(split_initial("gì"), ("g", "i"))
        self.assertEqual(split_initial("gìn"), ("g", "in"))
        self.assertEqual(split_initial("quà"), ("qu", "a"))
        self.assertEqual(split_initial("quy"), ("qu", "y"))
        self.assertEqual(split_initial("nghỉ"), ("ngh", "i"))
        self.assertEqual(split_initial("trăng"), ("tr", "ăng"))
        self.assertEqual(split_initial("yêu"), ("", "yêu"))

    def test_rhymes(self):
        self.assertEqual(rhyme_key("hoa"), "oa")
        self.assertEqual(rhyme_key("nhà"), "a")
        self.assertTrue(same_rhyme("hoa", "nhà", allow_thong=True))
        self.assertFalse(same_rhyme("hoa", "nhà", allow_thong=False))
        self.assertEqual(rhyme_key("xuân", "thong"), "ân")
        self.assertEqual(rhyme_key("quân", "thong"), "ân")
        self.assertTrue(same_rhyme("xuân", "quân"))
        self.assertTrue(same_rhyme("thuỷ", "thi"))
        self.assertFalse(same_rhyme("trời", "ai", allow_thong=False))

    def test_valid_syllable(self):
        for w in ("thân", "trăng", "giếng", "quyên", "quyết", "thuở",
                  "khuỷu", "yểng", "hận", "khi"):
            self.assertTrue(is_valid_syllable(w), w)
        for w in ("hậnkhi", "chờrạo", "letter", "ậnkhi", "dôộc"):
            self.assertFalse(is_valid_syllable(w), w)


class TestRules(unittest.TestCase):
    def test_rhyme_lines(self):
        self.assertEqual(rhyme_line_indices(4, True), [0, 1, 3])
        self.assertEqual(rhyme_line_indices(4, False), [1, 3])
        self.assertEqual(rhyme_line_indices(8, True), [0, 1, 3, 5, 7])

    def test_tone_sequence(self):
        self.assertEqual(tone_sequence(8, BANG), ["B", "T", "T", "B", "B", "T", "T", "B"])
        self.assertEqual(tone_sequence(4, TRAC), ["T", "B", "B", "T"])

    def test_pattern(self):
        p = build_pattern(4, BANG, True)
        self.assertEqual([row["tone_2"] for row in p], ["B", "T", "T", "B"])
        self.assertEqual([row["tone_4"] for row in p], ["T", "B", "B", "T"])
        self.assertEqual([row["end_tone"] for row in p], ["B", "B", "T", "B"])


class TestChecker(unittest.TestCase):
    def test_valid_tu_tuyet(self):
        res = check_poem(BANH_TROI, genre=TU_TUYET)
        self.assertTrue(res.passed, res.summary())
        self.assertEqual(res.n_lines, 4)
        self.assertEqual(res.score, 1.0)

    def test_valid_bat_cu(self):
        res = check_poem(DEO_NGANG, genre=BAT_CU)
        self.assertTrue(res.passed, res.summary())
        self.assertEqual(res.n_lines, 8)

    def test_wrong_tone(self):
        lines = [line.split() for line in BANH_TROI.split("\n")]
        # Position 2 of line 2 (index 1) must stay Trắc; "nổi" is hỏi -> T,
        # replace it with a Bằng syllable.
        self.assertEqual(tone_class(lines[1][1]), "T")
        lines[1][1] = "tròn"  # Bằng
        res = check_poem(lines, genre=TU_TUYET)
        self.assertFalse(res.passed)
        self.assertTrue(any(e.line == 1 and e.syllable == 1 for e in res.errors))

    def test_wrong_rhyme(self):
        lines = [line.split() for line in BANH_TROI.split("\n")]
        lines[3][-1] = "trăng"  # Bằng but a different rhyme
        res = check_poem(lines, genre=TU_TUYET)
        self.assertFalse(res.passed)
        self.assertTrue(any(e.type == "rhyme" for e in res.errors))

    def test_structure_errors(self):
        res = check_poem("một câu thơ\nbảy tiếng thôi", genre=TU_TUYET)
        self.assertFalse(res.passed)
        self.assertTrue(any(e.type == "structure" for e in res.errors))
        self.assertTrue(any(e.type == "syllable_count" for e in res.errors))


class TestLexiconAndFSM(unittest.TestCase):
    def _mini_lexicon(self, poem_text: str) -> RhymeLexicon:
        poem = Poem.from_text(poem_text, genre=TU_TUYET)
        return build_lexicon([poem])

    def test_candidates(self):
        lex = self._mini_lexicon(BANH_TROI)
        b = lex.candidates(tone=BANG)
        t = lex.candidates(tone=TRAC)
        self.assertTrue(b and t)
        self.assertTrue(all(lex.syllables[s]["tone_class"] == BANG for s in b))
        self.assertIn("son", lex.candidates(tone=BANG, rhyme_class="on"))

    def test_fsm_syllable_sampling(self):
        lex = self._mini_lexicon(BANH_TROI)
        fsm = PoemFSM(4, lex, luat=BANG, line1_rhymes=True)
        seq = [s for line in Poem.from_text(BANH_TROI).lines for s in line]
        for syl in seq:
            allowed = fsm.allowed_syllables()
            self.assertIn(syl.lower(), allowed, f"not allowed at {fsm.position}: {syl}")
            fsm.commit(syl)
        self.assertTrue(fsm.finished)

    def test_token_walker(self):
        lex = self._mini_lexicon(BANH_TROI)
        seq = [s for line in Poem.from_text(BANH_TROI).lines for s in line]
        # One unique token per syllable, simulating a word-level tokenizer.
        mapping = {
            s: {"space": [i + 10], "bare": [i + 10]}
            for i, s in enumerate(sorted(set(seq)))
        }
        tm = TokenMap(mapping)
        fsm = PoemFSM(4, lex, luat=BANG, line1_rhymes=True)
        walker = SyllableTokenFSM(fsm, tm, eos_token_id=9999, prompt_len=0)
        ids: list[int] = []
        for syl in seq:
            for tid in tm.sequence(syl, leading_space=True):
                self.assertIn(tid, walker.allowed_token_ids(),
                              f"token {tid} ({syl}) rejected at {fsm.position}")
                ids.append(tid)
                walker.observe(ids)
        if not walker.finished:
            self.assertIn(9999, walker.allowed_token_ids())
            ids.append(9999)
            walker.observe(ids)
        self.assertTrue(walker.finished)
        self.assertEqual(fsm.committed, [s.lower() for s in seq])

    def test_prefix_ambiguity_recomputes_rhyme(self):
        # "hoa" is a complete syllable and a token prefix of "hoan"; the
        # walker must defer the commit, then pin the *longer* syllable's rhyme.
        syllables = {
            "hoa": {"count": 1, "tone": "ngang", "tone_class": "B",
                    "rhyme": "oa", "rhyme_loose": "a"},
            "hoan": {"count": 1, "tone": "ngang", "tone_class": "B",
                     "rhyme": "oan", "rhyme_loose": "an"},
        }
        lex = RhymeLexicon(
            syllables=syllables,
            classes_chinh={"oa": ["hoa"], "oan": ["hoan"]},
            classes_thong={"a": ["hoa"], "an": ["hoan"]},
            allow_thong=True,
        )
        tm = TokenMap({
            "hoa": {"space": [10], "bare": [10]},
            "hoan": {"space": [10, 11], "bare": [10, 11]},
        })
        fsm = PoemFSM(4, lex, luat=BANG, line1_rhymes=True)
        fsm.syl = 6  # jump to the first line-end (rhyme position)
        walker = SyllableTokenFSM(fsm, tm, eos_token_id=99, prompt_len=0)
        self.assertIn(10, walker.allowed_token_ids())
        walker.observe([10])
        self.assertIn(11, walker.allowed_token_ids())
        walker.observe([10, 11])
        self.assertEqual(fsm.rhyme_class, "an")
        self.assertEqual(fsm.committed, ["hoan"])


class TestDataPipeline(unittest.TestCase):
    def test_clean_content(self):
        raw = "đẩy hoa dun lá khỏi tay trời , <\n> nghĩ lại tình duyên luống ngậm ngùi ."
        lines = clean_content(raw)
        self.assertEqual(len(lines), 2)
        self.assertEqual(len(lines[0]), 7)
        self.assertEqual(len(lines[1]), 7)

    def test_classify(self):
        row = {
            "content": "\n".join(["một hai ba bốn năm sáu bảy"] * 4),
            "genre": "bảy chữ",
            "specific_genre": "",
        }
        genre, reason = classify_row(row)
        self.assertEqual(genre, TU_TUYET)
        self.assertEqual(reason, "genre_shape")
        row["genre"] = "lục bát"
        self.assertIsNone(classify_row(row)[0])


if __name__ == "__main__":
    unittest.main()
