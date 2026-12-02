"""End-to-end inference: prompt -> PhoGPT -> FSM -> checker -> candidate.

The model layer is lazy.  The symbolic pipeline can be exercised without a GPU
by passing ``bundle=None`` (used by the demo's checker-only mode).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .checker import check_poem
from .constants import (
    BANG,
    BAT_CU,
    BEST_OF_N,
    GENRE_LINES,
    SYLLABLES_PER_LINE,
    TU_TUYET,
)
from .fsm import FSMLogitsProcessor, PoemFSM, PoemStoppingCriteria
from .lexicon import RhymeLexicon
from .linguistics import split_syllables
from .prompts import build_prompt
from .schema import CheckResult, Poem
from .token_mapping import TokenMap


@dataclass
class Generation:
    topic: str
    genre: str
    lines: list[list[str]]
    text: str
    used_fsm: bool
    candidate_index: int = 0
    result: CheckResult | None = None
    parsed_text: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return bool(self.result and self.result.passed)

    @property
    def score(self) -> float:
        return self.result.score if self.result else 0.0

    def to_dict(self) -> dict:
        return {
            "topic": self.topic,
            "genre": self.genre,
            "lines": self.lines,
            "text": self.text,
            "used_fsm": self.used_fsm,
            "candidate_index": self.candidate_index,
            "score": self.score,
            "passed": self.passed,
            "result": self.result.to_dict() if self.result else None,
            "parsed_text": self.parsed_text,
            "meta": self.meta,
        }


def syllables_to_lines(syllables: list[str], n_lines: int) -> list[list[str]]:
    return [
        syllables[i * SYLLABLES_PER_LINE:(i + 1) * SYLLABLES_PER_LINE]
        for i in range(n_lines)
    ]


def extract_windows(text: str, n_lines: int, max_windows: int = 4) -> list[list[list[str]]]:
    """Turn free-form model output into candidate n_lines x 7 poems."""
    syllables = split_syllables(text, only_vietnamese=True)
    need = n_lines * SYLLABLES_PER_LINE
    if len(syllables) < need:
        return [syllables_to_lines(syllables, n_lines)]
    if len(syllables) == need:
        return [syllables_to_lines(syllables, n_lines)]
    last = len(syllables) - need
    offsets = sorted({0, last, last // 2, last // 3, (2 * last) // 3})
    offsets = offsets[:max_windows]
    return [
        syllables_to_lines(syllables[o:o + need], n_lines)
        for o in offsets
    ]


def _best_check(lines: list[list[str]], genre: str) -> CheckResult:
    return check_poem(Poem(id="gen", lines=lines, genre=genre), genre=genre)


def _tokenizer_call(tokenizer, prompt: str):
    try:
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    except TypeError:
        enc = tokenizer(prompt, return_tensors="pt")
    return enc


def generate_candidate(
    bundle,
    topic: str,
    genre: str,
    lexicon: RhymeLexicon | None = None,
    token_map: TokenMap | None = None,
    use_fsm: bool = True,
    luat: str = BANG,
    line1_rhymes: bool = True,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: int | None = None,
    prompt: str | None = None,
    few_shot: bool = True,
    candidate_index: int = 0,
) -> Generation:
    import torch

    model, tokenizer = bundle.model, bundle.tokenizer
    device = next(model.parameters()).device
    n_lines = GENRE_LINES[genre]
    if prompt is None:
        prompt = build_prompt(topic, genre, tokenizer=tokenizer, few_shot=few_shot)

    if seed is not None:
        torch.manual_seed(seed)
        random.seed(seed)

    enc = _tokenizer_call(tokenizer, prompt)
    input_ids = enc.input_ids.to(device)
    attention_mask = getattr(enc, "attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    prompt_len = int(input_ids.shape[1])

    gen_kwargs = dict(
        max_new_tokens=n_lines * SYLLABLES_PER_LINE * 8 + 32,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        top_k=0,
        repetition_penalty=1.05,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    if attention_mask is not None:
        gen_kwargs["attention_mask"] = attention_mask

    fsm = None
    if use_fsm:
        if lexicon is None or token_map is None:
            raise ValueError("use_fsm=True requires a lexicon and a token map")
        if token_map.model and bundle.model_name != token_map.model:
            raise ValueError(
                f"Token map was built for {token_map.model!r}, but the loaded "
                f"model is {bundle.model_name!r}. Rebuild the map with "
                f"scripts/build_token_mapping.py --model {bundle.model_name}, "
                "or run with --mode no_fsm."
            )
        fsm = PoemFSM(
            n_lines=n_lines,
            lexicon=lexicon,
            luat=luat,
            line1_rhymes=line1_rhymes,
        )
        processor = FSMLogitsProcessor(
            fsm=fsm,
            token_map=token_map,
            prompt_len=prompt_len,
            eos_token_id=tokenizer.eos_token_id,
        )
        from transformers import LogitsProcessorList, StoppingCriteriaList

        gen_kwargs["logits_processor"] = LogitsProcessorList([processor])
        gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
            [PoemStoppingCriteria(processor)]
        )

    with torch.no_grad():
        output = model.generate(input_ids, **gen_kwargs)

    generated = output[0, prompt_len:]
    decoded = tokenizer.decode(generated.tolist(), skip_special_tokens=True)
    windows = extract_windows(decoded, n_lines)
    best_lines = windows[0]
    best_res = _best_check(best_lines, genre)
    for lines in windows[1:]:
        res = _best_check(lines, genre)
        if (res.passed, res.score) > (best_res.passed, best_res.score):
            best_lines, best_res = lines, res

    meta = {
        "prompt": prompt,
        "decoded": decoded,
        "fsm": fsm.snapshot() if fsm else None,
        "n_windows": len(windows),
        "temperature": temperature,
        "top_p": top_p,
    }
    return Generation(
        topic=topic,
        genre=genre,
        lines=best_lines,
        text="\n".join(" ".join(line) for line in best_lines),
        used_fsm=use_fsm,
        candidate_index=candidate_index,
        result=best_res,
        parsed_text=decoded,
        meta=meta,
    )


def generate_poem(
    bundle,
    topic: str,
    genre: str,
    lexicon: RhymeLexicon | None = None,
    token_map: TokenMap | None = None,
    use_fsm: bool = True,
    best_of_n: int = BEST_OF_N,
    luat: str = BANG,
    line1_rhymes: bool = True,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: int = 20241202,
    prompt: str | None = None,
    few_shot: bool = True,
) -> Generation:
    """Generate Best-of-N candidates and keep the best checker score."""
    candidates = []
    for i in range(max(1, best_of_n)):
        gen = generate_candidate(
            bundle,
            topic,
            genre,
            lexicon=lexicon,
            token_map=token_map,
            use_fsm=use_fsm,
            luat=luat,
            line1_rhymes=line1_rhymes,
            temperature=temperature,
            top_p=top_p,
            seed=seed + i,
            prompt=prompt,
            few_shot=few_shot,
            candidate_index=i,
        )
        candidates.append(gen)
        # Best-of-N early stop when the candidate already scores >= τ
        # (the plan's τ is a full pass).
        if gen.passed:
            break
    candidates.sort(key=lambda g: (g.passed, g.score), reverse=True)
    best = candidates[0]
    best.meta["candidates"] = [
        {"index": c.candidate_index, "score": c.score, "passed": c.passed,
         "text": c.text}
        for c in candidates
    ]
    return best


def checker_only(
    text: str,
    genre: str = TU_TUYET,
    allow_thong: bool = True,
) -> Generation:
    """Parse and check a poem without loading any model."""
    n_lines = GENRE_LINES[genre]
    windows = extract_windows(text, n_lines)
    best_lines = windows[0]
    best_res = check_poem(Poem(id="input", lines=best_lines, genre=genre),
                          allow_thong=allow_thong)
    for lines in windows[1:]:
        res = check_poem(Poem(id="input", lines=lines, genre=genre),
                         allow_thong=allow_thong)
        if (res.passed, res.score) > (best_res.passed, best_res.score):
            best_lines, best_res = lines, res
    return Generation(
        topic="",
        genre=genre,
        lines=best_lines,
        text="\n".join(" ".join(line) for line in best_lines),
        used_fsm=False,
        result=best_res,
        parsed_text=text,
    )
