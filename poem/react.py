"""ReAct-style repair loop (Khối 3 extension).

Three triggers drive the feedback message:

1. structure  — wrong number of lines or syllables;
2. rhyme      — end rhyme / rhyme tone problems;
3. tone       — Bằng–Trắc or niêm problems.

The loop is deliberately bounded (``max_retries=K=2`` in the plan).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .constants import BANG, BEST_OF_N, MAX_RETRIES
from .pipeline import Generation, generate_poem
from .prompts import build_repair_prompt


@dataclass
class ReactResult:
    generation: Generation
    attempts: list[Generation] = field(default_factory=list)
    retries: int = 0

    @property
    def passed(self) -> bool:
        return self.generation.passed

    @property
    def score(self) -> float:
        return self.generation.score

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "score": self.score,
            "retries": self.retries,
            "generation": self.generation.to_dict(),
            "attempts": [a.to_dict() for a in self.attempts],
        }


def react_triggers(result) -> list[str]:
    triggers = []
    if result is None:
        return ["none"]
    types = {e.type for e in result.errors}
    if types & {"structure", "syllable_count"}:
        triggers.append("structure")
    if types & {"rhyme", "rhyme_tone"}:
        triggers.append("rhyme")
    if types & {"tone", "niem"}:
        triggers.append("tone")
    return triggers or ["none"]


def generate_with_react(
    bundle,
    topic: str,
    genre: str,
    lexicon,
    token_map,
    use_fsm: bool = True,
    best_of_n: int = BEST_OF_N,
    max_retries: int = MAX_RETRIES,
    luat: str = BANG,
    line1_rhymes: bool = True,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: int = 20241202,
) -> ReactResult:
    """Generate, check, and feed symbolic errors back to the model."""
    tokenizer = bundle.tokenizer
    first = generate_poem(
        bundle, topic, genre,
        lexicon=lexicon, token_map=token_map,
        use_fsm=use_fsm, best_of_n=best_of_n,
        luat=luat, line1_rhymes=line1_rhymes,
        temperature=temperature, top_p=top_p, seed=seed,
    )
    attempts = [first]
    if first.passed:
        return ReactResult(first, attempts, retries=0)

    for retry in range(max_retries):
        prev = attempts[-1]
        errors = [e.to_dict() for e in (prev.result.errors if prev.result else [])]
        repair_prompt = build_repair_prompt(
            topic, genre, prev.text, errors, tokenizer=tokenizer, few_shot=False
        )
        gen = generate_poem(
            bundle, topic, genre,
            lexicon=lexicon, token_map=token_map,
            use_fsm=use_fsm, best_of_n=best_of_n,
            luat=luat, line1_rhymes=line1_rhymes,
            temperature=temperature, top_p=top_p,
            seed=seed + 100 * (retry + 1),
            prompt=repair_prompt,
            few_shot=False,
        )
        gen.meta["react_retry"] = retry + 1
        gen.meta["react_triggers"] = react_triggers(prev.result)
        gen.meta["react_feedback"] = errors
        attempts.append(gen)
        if gen.passed:
            break

    best = max(attempts, key=lambda g: (g.passed, g.score))
    return ReactResult(
        generation=best,
        attempts=attempts,
        retries=len(attempts) - 1,
    )
