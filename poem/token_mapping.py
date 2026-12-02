"""Khối 0/3 — map PhoGPT tokens to Vietnamese syllables.

PhoGPT uses a byte-level BPE vocabulary of 20,480 tokens.  Many common
syllables are a single token (with a leading ``Ġ`` for word starts), while
others are 2–4 tokens.  The FSM therefore works on *token sequences*, not on
a single "syllable token": a trie of token ids is built for the syllables
allowed at the current position.

This module also produces the plan's ``phogpt_vocab_bt_van.json`` artifact and
the AC1 coverage report (how many syllables the tokenizer can represent).
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Protocol

from .constants import TOKEN_MAPPING
from .linguistics import analyze, is_valid_syllable, nfc, split_syllables


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False): ...
    def decode(self, ids, skip_special_tokens: bool = True) -> str: ...
    def get_vocab(self) -> dict[str, int]: ...
    def id_to_token(self, i: int) -> str | None: ...


def load_tokenizer(tokenizer_path: str | Path | None = None, model_name: str = "vinai/PhoGPT-4B-Chat"):
    """Load a HF tokenizer from a local tokenizer.json or the Hub.

    ``tokenizers.Tokenizer`` (fast, standalone) is preferred when a local
    ``tokenizer.json`` is available; otherwise Transformers is used.
    """
    if tokenizer_path is not None:
        path = Path(tokenizer_path)
        if path.suffix == ".json" and path.exists():
            from tokenizers import Tokenizer

            return Tokenizer.from_file(str(path))
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)


def encode_text(tok: TokenizerLike, text: str) -> list[int]:
    return list(tok.encode(text, add_special_tokens=False).ids)


def decode_ids(tok: TokenizerLike, ids: Iterable[int]) -> str:
    return tok.decode(list(ids), skip_special_tokens=True)


@dataclass
class TrieNode:
    children: dict[int, "TrieNode"] = field(default_factory=dict)
    syllables: set[str] = field(default_factory=set)

    @property
    def terminal(self) -> bool:
        return bool(self.syllables)

    def __len__(self) -> int:
        return len(self.children)


@dataclass
class SyllableTrie:
    root: TrieNode
    n_syllables: int
    n_nodes: int

    def first_tokens(self) -> set[int]:
        return set(self.root.children)

    def walk(self, node: TrieNode, token_id: int) -> TrieNode | None:
        return node.children.get(token_id)


def build_trie(
    sequences: dict[str, list[int]],
) -> SyllableTrie:
    root = TrieNode()
    nodes = 1
    for syllable, ids in sequences.items():
        if not ids:
            continue
        node = root
        for tid in ids:
            child = node.children.get(tid)
            if child is None:
                child = TrieNode()
                node.children[tid] = child
                nodes += 1
            node = child
        node.syllables.add(syllable)
    return SyllableTrie(root=root, n_syllables=len(sequences), n_nodes=nodes)


class TokenMap:
    """Syllable -> token-id sequence mapping with lazy trie construction."""

    def __init__(
        self,
        syllable_sequences: dict[str, dict[str, list[int]]],
        model: str = "",
        coverage: dict | None = None,
    ):
        self.sequences = {
            str(k).lower(): v for k, v in syllable_sequences.items()
        }
        self.model = model
        self.coverage = coverage or {}
        self._trie_cache: dict[tuple[str, bool], SyllableTrie] = {}

    @classmethod
    def from_json(cls, path: Path | str = TOKEN_MAPPING / "phogpt_syllables.json") -> "TokenMap":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["syllables"], d.get("model", ""), d.get("coverage", {}))

    def save(self, path: Path | str = TOKEN_MAPPING / "phogpt_syllables.json") -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "model": self.model,
                    "syllables": self.sequences,
                    "coverage": self.coverage,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return path

    def sequence(self, syllable: str, leading_space: bool = True) -> list[int]:
        entry = self.sequences.get(syllable.lower())
        if not entry:
            return []
        return entry["space"] if leading_space else entry["bare"]

    def has(self, syllable: str) -> bool:
        return syllable.lower() in self.sequences

    def trie(self, syllables: Iterable[str], leading_space: bool = True) -> SyllableTrie:
        key = (frozenset(syllables), leading_space)
        cached = self._trie_cache.get(key)
        if cached is not None:
            return cached
        seqs: dict[str, list[int]] = {}
        for syl in syllables:
            ids = self.sequence(syl, leading_space)
            if ids:
                seqs[syl] = ids
        built = build_trie(seqs)
        if len(self._trie_cache) > 32:
            self._trie_cache.clear()
        self._trie_cache[key] = built
        return built


def build_syllable_mapping(
    syllables: Iterable[str],
    tokenizer_path: str | Path | None = None,
    model_name: str = "vinai/PhoGPT-4B-Chat",
    counts: dict[str, int] | None = None,
) -> TokenMap:
    tok = load_tokenizer(tokenizer_path, model_name)
    unique = sorted({nfc(s).lower() for s in syllables if s})
    seqs: dict[str, dict[str, list[int]]] = {}
    single = multi = empty = 0
    freq_single = freq_total = 0
    for syl in unique:
        bare = encode_text(tok, syl)
        space = encode_text(tok, " " + syl)
        if not bare:
            empty += 1
            continue
        if len(space) == 1:
            single += 1
        else:
            multi += 1
        if counts:
            c = counts.get(syl, 0)
            freq_total += c
            if len(space) == 1:
                freq_single += c
        seqs[syl] = {"bare": bare, "space": space}

    coverage = {
        "n_syllables": len(unique),
        "single_token_with_space": single,
        "multi_token_with_space": multi,
        "empty": empty,
        "single_token_pct": round(100 * single / max(1, len(unique)), 2),
        "representable_pct": round(100 * (len(unique) - empty) / max(1, len(unique)), 2),
        "frequency_weighted_single_token_pct": (
            round(100 * freq_single / freq_total, 2) if freq_total else None
        ),
    }
    return TokenMap(seqs, model=model_name, coverage=coverage)


def analyse_vocab(tok: TokenizerLike) -> dict:
    """Token-id -> (syllable, tone, rhyme) for single-token syllables."""
    vocab = tok.get_vocab()
    rows = {}
    for token, tid in vocab.items():
        if token in ("<unk>", "<s>", "</s>", "<pad>"):
            continue
        text = decode_ids(tok, [tid]).strip()
        text = text.replace("Ġ", " ").strip()  # safety for Ġ
        text = text.lower()
        if not text or " " in text or not is_valid_syllable(text):
            continue
        info = analyze(text)
        rows[str(tid)] = {
            "token": token,
            "syllable": text,
            "tone": info["tone"],
            "tone_class": info["tone_class"],
            "rhyme": info["rhyme"],
            "rhyme_loose": info["rhyme_loose"],
        }
    return {"n_tokens": len(vocab), "n_syllable_tokens": len(rows), "tokens": rows}


def write_token_artifacts(
    token_map: TokenMap,
    tokenizer_path: str | Path | None = None,
    out_dir: Path = TOKEN_MAPPING,
    model_name: str = "vinai/PhoGPT-4B-Chat",
) -> dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"syllables": str(token_map.save(out_dir / "phogpt_syllables.json"))}
    try:
        tok = load_tokenizer(tokenizer_path, model_name)
        doc = analyse_vocab(tok)
        p = out_dir / "phogpt_vocab_bt_van.json"
        p.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        paths["vocab_bt_van"] = str(p)
        paths["coverage"] = str(_write_json(out_dir / "coverage.json", token_map.coverage))
    except Exception as exc:  # pragma: no cover - tokenizer may be unavailable
        paths["error"] = f"vocab analysis skipped: {exc}"
    return paths


def _write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def syllable_counts_from_poems(poems) -> Counter:
    counts: Counter[str] = Counter()
    for poem in poems:
        for line in poem.lines:
            for syl in line:
                counts[syl.lower()] += 1
    return counts
