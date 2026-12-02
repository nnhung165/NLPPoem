"""Khối 6 — evaluation metrics for the checker and the generation branches."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

from .checker import check_poem
from .constants import OUTPUTS
from .linguistics import split_syllables
from .schema import CheckResult, Poem


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def evaluate_gold_set(
    clean_docs: list[dict],
    perturb_docs: list[dict],
    allow_thong: bool = True,
) -> dict:
    """Poem-level and error-level F1 on the 50 clean + 50 perturbed set."""
    docs = [(d, 0) for d in clean_docs] + [(d, 1) for d in perturb_docs]
    tp = fp = fn = tn = 0
    err_tp = err_fp = err_fn = 0
    per_doc = []

    for doc, y_true in docs:
        poem = Poem(id=doc.get("id", ""), lines=doc["lines"], genre=doc.get("genre", ""))
        res = check_poem(poem, allow_thong=allow_thong)
        y_pred = 0 if res.passed else 1
        if y_true and y_pred:
            tp += 1
        elif y_true and not y_pred:
            fn += 1
        elif not y_true and y_pred:
            fp += 1
        else:
            tn += 1

        if y_true:
            true_positions = {
                (e["line"], e["syllable"]) for e in doc.get("errors", [])
            }
            pred_positions = res.error_positions()
            err_tp += len(true_positions & pred_positions)
            err_fp += len(pred_positions - true_positions)
            err_fn += len(true_positions - pred_positions)
        else:
            # A clean poem has no true errors; every prediction is a false positive.
            err_fp += len(res.error_positions())

        per_doc.append(
            {
                "id": doc.get("id", ""),
                "label": "invalid" if y_true else "valid",
                "predicted": "invalid" if y_pred else "valid",
                "score": res.score,
                "errors": [e.to_dict() for e in res.errors],
            }
        )

    poem_metrics = prf(tp, fp, fn)
    poem_metrics.update(
        {
            "accuracy": round((tp + tn) / max(1, tp + tn + fp + fn), 4),
            "tn": tn,
            "n_clean": len(clean_docs),
            "n_perturb": len(perturb_docs),
        }
    )
    error_metrics = prf(err_tp, err_fp, err_fn)
    return {
        "poem_level": poem_metrics,
        "error_level": error_metrics,
        "per_poem": per_doc,
    }


def rule_compliance_rate(results: Iterable[CheckResult]) -> float:
    results = list(results)
    if not results:
        return 0.0
    return sum(1 for r in results if r.passed) / len(results)


def distinct_n(texts: Iterable[str], n: int = 1) -> float:
    """Distinct-n over syllable n-grams (higher = more diverse)."""
    grams: list[tuple] = []
    for text in texts:
        syl = split_syllables(text if isinstance(text, str) else str(text))
        grams.extend(tuple(syl[i:i + n]) for i in range(max(0, len(syl) - n + 1)))
    if not grams:
        return 0.0
    return len(set(grams)) / len(grams)


def aggregate_check_results(results: Iterable[CheckResult]) -> dict:
    results = list(results)
    types: Counter[str] = Counter()
    for res in results:
        for e in res.errors:
            types[e.type] += 1
    return {
        "n": len(results),
        "passed": sum(1 for r in results if r.passed),
        "compliance": round(rule_compliance_rate(results), 4),
        "mean_score": round(sum(r.score for r in results) / max(1, len(results)), 4),
        "error_types": dict(types),
    }


def branch_summary(generations: list, branch: str) -> dict:
    texts = [g.text for g in generations]
    results = [g.result for g in generations if g.result is not None]
    agg = aggregate_check_results(results)
    return {
        "branch": branch,
        **agg,
        "distinct_1": round(distinct_n(texts, 1), 4),
        "distinct_2": round(distinct_n(texts, 2), 4),
        "n_lines": sum(len(g.lines) for g in generations),
    }


def compare_branches(
    branches: dict[str, list],
    out_dir: Path = OUTPUTS,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [branch_summary(gens, name) for name, gens in branches.items()]
    (out_dir / "branch_comparison.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out_dir / "branch_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return {"rows": rows}


def bleu_rouge(references: list[str], hypotheses: list[str]) -> dict:
    """Optional BLEU/ROUGE — secondary metrics only (red line #5)."""
    out = {}
    try:
        import sacrebleu

        out["bleu"] = round(
            sacrebleu.corpus_bleu(hypotheses, [references]).score, 4
        )
    except Exception:
        out["bleu"] = None
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        scores = [scorer.score(r, h)["rougeL"].fmeasure for r, h in zip(references, hypotheses)]
        out["rougeL"] = round(sum(scores) / max(1, len(scores)), 4)
    except Exception:
        out["rougeL"] = None
    return out


def write_results(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
