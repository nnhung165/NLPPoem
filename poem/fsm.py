"""Khối 3/4a — FSM constrained decoding for Thất ngôn Đường luật.

Two layers:

``PoemFSM``
    Syllable-level automaton.  State = (line, syllable, rhyme already planted).
    ``allowed_syllables()`` asks the lexicon for the intersection of the valid
    tone class and (on rhyming line-ends) the planted rhyme class.

``SyllableTokenFSM``
    Token-level adapter.  A Vietnamese syllable may be 1–4 BPE tokens, so the
    adapter walks a trie of token sequences.  When a trie node is both a
    complete syllable and a prefix of a longer one, it keeps both options open
    and commits the syllable as soon as the next token proves it is finished.

The adapter is used by :class:`FSMLogitsProcessor`, a HuggingFace
``LogitsProcessor``.  The processor is created per generation, so its state
never leaks between Best-of-N candidates.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

from .constants import BANG, OPPOSITE, SYLLABLES_PER_LINE, TRAC
from .lexicon import RhymeLexicon
from .rules import END_POSITION, build_pattern, expected_tone, rhyme_line_indices
from .token_mapping import SyllableTrie, TokenMap, TrieNode

try:  # pragma: no cover - exercised only when transformers is installed
    from transformers import LogitsProcessor as _HFLogitsProcessor
    from transformers import StoppingCriteria as _HFStoppingCriteria
except Exception:  # pragma: no cover
    class _HFLogitsProcessor:  # type: ignore
        pass

    class _HFStoppingCriteria:  # type: ignore
        pass


@dataclass
class PoemFSM:
    n_lines: int
    lexicon: RhymeLexicon
    luat: str = BANG
    line1_rhymes: bool = True
    rhyme_class: str | None = None
    relax_rhyme: bool = False
    line: int = 0
    syl: int = 0
    fallbacks: int = 0
    committed: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.pattern = build_pattern(self.n_lines, self.luat, self.line1_rhymes)
        self.rhyme_lines = set(rhyme_line_indices(self.n_lines, self.line1_rhymes))

    # -- state ----------------------------------------------------------
    @property
    def finished(self) -> bool:
        return self.line >= self.n_lines

    @property
    def position(self) -> tuple[int, int]:
        return self.line, self.syl

    @property
    def is_first(self) -> bool:
        return self.line == 0 and self.syl == 0

    @property
    def at_line_end(self) -> bool:
        return self.syl == END_POSITION

    def clone(self) -> "PoemFSM":
        # Shallow copy: the lexicon, pattern and rhyme-line set are read-only
        # and must not be deep-copied for every look-ahead (they are large).
        new = copy.copy(self)
        new.committed = list(self.committed)
        return new

    def expected_tone(self) -> str | None:
        if self.finished:
            return None
        return expected_tone(self.pattern, self.line, self.syl)

    def is_rhyme_position(self) -> bool:
        return self.at_line_end and self.line in self.rhyme_lines

    # -- constraints ----------------------------------------------------
    def allowed_syllables(self) -> set[str]:
        """Syllables valid at the current position, with deadlock fallback."""
        if self.finished:
            return set()
        tone = self.expected_tone()
        rhyme = None
        if self.is_rhyme_position() and self.rhyme_class and not self.relax_rhyme:
            rhyme = self.rhyme_class

        pool = self.lexicon.candidates(tone=tone, rhyme_class=rhyme, min_count=1)
        if pool:
            return set(pool)

        # Deadlock: first relax the rhyme, then the tone, then anything.
        self.fallbacks += 1
        if rhyme is not None:
            pool = self.lexicon.candidates(tone=tone, rhyme_class=None, min_count=1)
        if not pool:
            pool = self.lexicon.candidates(tone=None, rhyme_class=None, min_count=1)
        return set(pool)

    def commit(self, syllable: str) -> None:
        """Consume one generated syllable and advance the automaton."""
        if self.finished:
            return
        if self.is_rhyme_position() and self.rhyme_class is None:
            self.rhyme_class = self.lexicon.class_of(syllable)
        self.committed.append(syllable)
        self.syl += 1
        if self.syl >= SYLLABLES_PER_LINE:
            self.syl = 0
            self.line += 1

    def state_key(self) -> tuple:
        return (self.line, self.syl, self.rhyme_class)


class SyllableTokenFSM:
    """Token-trie walker that keeps :class:`PoemFSM` in sync.

    The caller must feed the full token sequence, prompt included, through
    :meth:`observe` before asking for :meth:`allowed_token_ids`.  The prompt
    must end with a space so that ``" " + syllable`` token sequences apply.
    """

    def __init__(
        self,
        fsm: PoemFSM,
        token_map: TokenMap,
        eos_token_id: int | None = None,
        prompt_len: int = 0,
    ):
        self.fsm = fsm
        self.token_map = token_map
        self.eos_token_id = eos_token_id
        self.prompt_len = prompt_len

        self.trie: SyllableTrie | None = None
        self.node: TrieNode | None = None
        self.seq: list[int] = []
        self.last_len = prompt_len
        self.finished = False
        self.invalid = False
        self.next_trie: SyllableTrie | None = None
        self.next_syllable: str | None = None
        self._next_fsm: PoemFSM | None = None

        self._setup()

    # -- public ---------------------------------------------------------
    def observe(self, input_ids) -> None:
        """Consume every token generated since the last call."""
        if hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()
        # Support a single example (list[int]) or a batch of one ([[...]]).
        if input_ids and isinstance(input_ids[0], list):
            ids = input_ids[0]
        else:
            ids = list(input_ids)
        n = len(ids)
        if n <= self.last_len:
            return
        start = max(self.last_len, self.prompt_len)
        for tid in ids[start:n]:
            self._consume(int(tid))
        self.last_len = n

    def allowed_token_ids(self) -> set[int]:
        if self.finished:
            return {self.eos_token_id} if self.eos_token_id is not None else set()
        if self.invalid:
            return set()
        if self.node is None:
            self._setup()
        assert self.node is not None and self.trie is not None

        allowed = set(self.node.children)
        # A terminal node with children is also a valid place to stop the
        # syllable.  Allow the first token of the next position as well.
        if self.node.terminal and self.node.children:
            nxt = self._prepare_next()
            if nxt is None:
                if self.eos_token_id is not None:
                    allowed.add(self.eos_token_id)
            else:
                allowed |= set(nxt.root.children)
        return allowed

    def current_allowed_syllables(self) -> set[str]:
        return set(self.fsm.allowed_syllables())

    # -- setup ----------------------------------------------------------
    def _setup(self) -> None:
        """Build the trie for the current FSM position and reset to its root."""
        self.next_trie = None
        self.next_syllable = None
        self._next_fsm = None
        if self.fsm.finished:
            self.finished = True
            self.node = None
            return
        allowed = self.fsm.allowed_syllables()
        self.trie = self.token_map.trie(allowed, leading_space=True)
        if not self.trie.root.children:
            # No tokenisable syllable: retry with the full inventory.
            allowed = self.fsm.lexicon.candidates(tone=None, rhyme_class=None, min_count=1)
            self.trie = self.token_map.trie(allowed, leading_space=True)
            self.fsm.fallbacks += 1
        self.node = self.trie.root
        self.seq = []

    def _prepare_next(self) -> SyllableTrie | None:
        """For an ambiguous terminal node, build the next position's trie.

        The cache is keyed by the pending syllable: descending from "hoa" to
        a longer "hoan" must recompute the next position because the rhyme
        class pinned at a line-end can differ.
        """
        if not self.node or not self.node.syllables:
            return None
        syl = self._representative(self.node)
        if self.next_trie is not None and self.next_syllable == syl:
            return self.next_trie
        nxt_fsm = self.fsm.clone()
        nxt_fsm.commit(syl)
        self.next_syllable = syl
        self._next_fsm = nxt_fsm
        if nxt_fsm.finished:
            self.next_trie = None
            return None
        allowed = nxt_fsm.allowed_syllables()
        self.next_trie = self.token_map.trie(allowed, leading_space=True)
        return self.next_trie

    @staticmethod
    def _representative(node: TrieNode) -> str:
        return sorted(node.syllables)[0]

    # -- token walking --------------------------------------------------
    def _consume(self, tid: int) -> None:
        if self.finished:
            return
        if self.invalid:
            return
        if self.node is None:
            self._setup()
        assert self.node is not None

        if tid in self.node.children:
            self.node = self.node.children[tid]
            self.seq.append(tid)
            self._settle()
            return

        # The token does not continue the current syllable.  If the current
        # node is a complete syllable, commit it and treat tid as the first
        # token of the next syllable.
        if self.node.terminal:
            if tid == self.eos_token_id:
                # Only legal if committing the pending syllable finishes the
                # poem; otherwise the model tried to stop early.
                probe = self.fsm.clone()
                probe.commit(self._representative(self.node))
                if probe.finished:
                    self._commit_and_finish()
                else:
                    self.invalid = True
                return
            self._commit_current()
            if self.finished:
                if tid == self.eos_token_id:
                    return
                self.invalid = True
                return
            assert self.node is not None
            if tid in self.node.children:
                self.node = self.node.children[tid]
                self.seq.append(tid)
                self._settle()
                return
            self.invalid = True
            return

        # Not a continuation and not a complete syllable: the mask failed.
        self.invalid = True

    def _settle(self) -> None:
        """Commit a syllable once its token path is unambiguously complete."""
        assert self.node is not None
        while not self.finished and self.node.terminal and not self.node.children:
            syl = self._representative(self.node)
            self.fsm.commit(syl)
            self.seq = []
            if self.fsm.finished:
                self.finished = True
                self.node = None
                return
            allowed = self.fsm.allowed_syllables()
            self.trie = self.token_map.trie(allowed, leading_space=True)
            self.node = self.trie.root
            self.next_trie = None
            self.next_syllable = None
            self._next_fsm = None
            # Root is not terminal, so the loop exits.

    def _commit_current(self) -> None:
        assert self.node is not None
        syl = self._representative(self.node)
        self.fsm.commit(syl)
        self.seq = []
        if self.fsm.finished:
            self.finished = True
            self.node = None
            return
        allowed = self.fsm.allowed_syllables()
        self.trie = self.token_map.trie(allowed, leading_space=True)
        self.node = self.trie.root
        self.next_trie = None
        self.next_syllable = None
        self._next_fsm = None

    def _commit_and_finish(self) -> None:
        assert self.node is not None
        syl = self._representative(self.node)
        self.fsm.commit(syl)
        self.seq = []
        self.finished = True
        self.node = None

    # -- diagnostics ----------------------------------------------------
    def snapshot(self) -> dict:
        return {
            "line": self.fsm.line,
            "syllable": self.fsm.syl,
            "rhyme_class": self.fsm.rhyme_class,
            "committed": list(self.fsm.committed),
            "fallbacks": self.fsm.fallbacks,
            "finished": self.finished,
            "invalid": self.invalid,
        }


class FSMLogitsProcessor(_HFLogitsProcessor):
    """HuggingFace logits processor backed by :class:`SyllableTokenFSM`."""

    def __init__(
        self,
        fsm: PoemFSM,
        token_map: TokenMap,
        prompt_len: int,
        eos_token_id: int | None = None,
    ):
        self.walker = SyllableTokenFSM(fsm, token_map, eos_token_id, prompt_len)
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores):
        self.walker.observe(input_ids)
        allowed = self.walker.allowed_token_ids()
        if not allowed:
            return scores
        import torch

        allowed_ids = sorted(i for i in allowed if 0 <= i < scores.shape[-1])
        if not allowed_ids:
            return scores
        mask = torch.full_like(scores, float("-inf"))
        mask[:, allowed_ids] = 0
        return scores + mask


class PoemStoppingCriteria(_HFStoppingCriteria):
    """Stop once the FSM has committed all lines (or hit an invalid state)."""

    def __init__(self, processor: FSMLogitsProcessor):
        self.processor = processor

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        self.processor.walker.observe(input_ids)
        return self.processor.walker.finished


def plan_from_config(
    n_lines: int,
    lexicon: RhymeLexicon,
    luat: str = BANG,
    line1_rhymes: bool = True,
) -> PoemFSM:
    return PoemFSM(
        n_lines=n_lines,
        lexicon=lexicon,
        luat=luat,
        line1_rhymes=line1_rhymes,
    )
