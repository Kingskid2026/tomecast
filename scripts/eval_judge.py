"""Measure the judge on the hand-labelled gold set: accuracy, CPU speed and peak memory.

Not part of the app or the test suite (it runs a real model). Usage::

    uv run python scripts/eval_judge.py --server PATH/llama-server --model PATH/model.gguf \\
        --threads 4 --out results.json [tests/data/judge/NAME.tsv ...]

``--device Vulkan0`` runs it on that graphics card (with llama.cpp's Vulkan build as
``--server``), with every layer there, as the AI pass does.

With no files it uses every gold file in ``tests/data/judge``. Each file is one run of lines
from a public-domain book, as Tomecast's readers give them, with chapter titles as lines of
their own (as an untagged book looks). Each line has a gold label (``keep``, ``drop``,
``chapter_start``, or ``either`` where both answers are fine; ``either`` lines aren't scored)
and says whether Tomecast's cleanup rules already remove it.

For each file it reports precision and recall for "drop" and "chapter_start", both for the
model's own labels and after the guards, and the real text lost: gold ``keep`` and
``chapter_start`` lines that were dropped (and how many of them read as sentences). "Junk
the rules miss" counts the gold ``drop`` lines the cleanup rules don't already remove. Every
disagreement is printed so it can be checked by eye.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from tomecast.ai.judge import (
    JudgeOptions,
    JudgeStopped,
    Stats,
    Verdict,
    apply_verdicts,
    judge_lines,
    looks_like_sentence,
)
from tomecast.ai.llama import GREEDY, LIQUID_SAMPLING, LlamaModel, judge_config

KEEP, DROP, START, EITHER = "keep", "drop", "chapter_start", "either"
GOLD = Path(__file__).resolve().parent.parent / "tests" / "data" / "judge"


@dataclass(frozen=True, slots=True)
class Gold:
    """One gold file: lines, their labels, and whether the cleanup rules remove them."""

    name: str
    lines: tuple[str, ...]
    labels: tuple[str, ...]
    by_rules: tuple[bool, ...]


def read_gold(path: Path) -> Gold:
    lines: list[str] = []
    labels: list[str] = []
    by_rules: list[bool] = []
    for row in path.read_text("utf-8").splitlines():
        if not row or row.startswith("#"):
            continue
        label, rules, line = row.split("\t", 2)
        if label not in (KEEP, DROP, START, EITHER) or rules not in ("rules", "-"):
            raise ValueError(f"{path.name}: bad row {row[:60]!r}")
        labels.append(label)
        by_rules.append(rules == "rules")
        lines.append(line)
    return Gold(path.stem, tuple(lines), tuple(labels), tuple(by_rules))


def labels_from(count: int, verdicts: dict[int, Verdict]) -> list[str]:
    labels = [KEEP] * count
    for index, verdict in verdicts.items():
        labels[index] = verdict.value
    return labels


def guarded(lines: Sequence[str], verdicts: dict[int, Verdict], options: JudgeOptions) -> list[str]:
    edit = apply_verdicts(lines, verdicts, options)
    labels = [KEEP] * len(lines)
    for index in edit.dropped:
        labels[index] = DROP
    for index in edit.starts:
        labels[index] = START
    return labels


def counts(expected: Sequence[str], got: Sequence[str], label: str) -> dict[str, float]:
    scored = [i for i, e in enumerate(expected) if e != EITHER]
    tp = sum(1 for i in scored if expected[i] == label and got[i] == label)
    fp = sum(1 for i in scored if expected[i] != label and got[i] == label)
    fn = sum(1 for i in scored if expected[i] == label and got[i] != label)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(tp / (tp + fp), 3) if tp + fp else 1.0,
        "recall": round(tp / (tp + fn), 3) if tp + fn else 1.0,
    }


def score(gold: Gold, got: Sequence[str]) -> dict[str, object]:
    lost = [i for i, e in enumerate(gold.labels) if e in (KEEP, START) and got[i] == DROP]
    missed_by_rules = [i for i, e in enumerate(gold.labels) if e == DROP and not gold.by_rules[i]]
    return {
        "drop": counts(gold.labels, got, DROP),
        "chapter_start": counts(gold.labels, got, START),
        "real_lines_dropped": len(lost),
        "real_sentences_dropped": sum(1 for i in lost if looks_like_sentence(gold.lines[i])),
        "real_words_dropped": sum(len(gold.lines[i].split()) for i in lost),
        "real_dropped_examples": [gold.lines[i][:80] for i in lost[:10]],
        "junk_rules_miss": len(missed_by_rules),
        "junk_rules_miss_dropped": sum(1 for i in missed_by_rules if got[i] == DROP),
    }


def peak_rss_mb(pid: int | None) -> float:
    if pid is None:
        return 0.0
    for row in Path(f"/proc/{pid}/status").read_text().splitlines():
        if row.startswith("VmHWM:"):
            return int(row.split()[1]) / 1024
    return 0.0


def total(results: dict[str, dict[str, object]], stage: str) -> dict[str, object]:
    """Sums over every file, with precision and recall worked out from the sums."""
    out: dict[str, object] = {}
    for label in ("drop", "chapter_start"):
        tp = fp = fn = 0
        for result in results.values():
            part = result[stage]
            assert isinstance(part, dict)
            numbers = part[label]
            tp, fp, fn = tp + numbers["tp"], fp + numbers["fp"], fn + numbers["fn"]
        out[label] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(tp / (tp + fp), 3) if tp + fp else 1.0,
            "recall": round(tp / (tp + fn), 3) if tp + fn else 1.0,
        }
    for key in (
        "real_lines_dropped",
        "real_sentences_dropped",
        "real_words_dropped",
        "junk_rules_miss",
        "junk_rules_miss_dropped",
    ):
        sum_ = 0
        for result in results.values():
            part = result[stage]
            assert isinstance(part, dict)
            sum_ += int(part[key])
        out[key] = sum_
    return out


def rescore(path: Path, options: JudgeOptions) -> dict[str, object]:
    """Score a saved run's model labels again with the current guards (no model runs)."""
    saved = json.loads(path.read_text("utf-8"))
    books: dict[str, dict[str, object]] = {}
    for name, result in saved["books"].items():
        gold = read_gold(GOLD / f"{name}.tsv")
        model: list[str] = result["model_labels"]
        verdicts = {i: Verdict(label) for i, label in enumerate(model) if label != KEEP}
        final = guarded(gold.lines, verdicts, options)
        books[name] = {"model": score(gold, model), "guarded": score(gold, final)}
        for i, (e, m, g) in enumerate(zip(gold.labels, model, final, strict=True)):
            if e != EITHER and (e != m or e != g):
                print(f"   {name} [{i + 1}] gold {e}, model {m}, final {g}: {gold.lines[i][:70]!r}")
    return {
        "total": {"model": total(books, "model"), "guarded": total(books, "guarded")},
        "books": books,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", nargs="*", type=Path)
    parser.add_argument("--server", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--rescore", type=Path, help="score a saved run with the current guards")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--device", help="a card as `llama-server --list-devices` names it (Vulkan0); CPU if none"
    )
    parser.add_argument("--context", type=int, default=16_384)
    parser.add_argument("--window", type=int, default=JudgeOptions().window_lines)
    parser.add_argument(
        "--context-lines", type=int, default=JudgeOptions().context_lines, help="lines of context"
    )
    parser.add_argument("--no-example", action="store_true", help="no worked example (few-shot)")
    parser.add_argument("--sampling", choices=("liquid", "greedy"), default="liquid")
    parser.add_argument("--thinking", type=int, default=0, help="a thinking budget in tokens")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--quiet", action="store_true", help="don't print each disagreement")
    args = parser.parse_args()
    options = replace(
        JudgeOptions(),
        window_lines=args.window,
        context_lines=args.context_lines,
        example=not args.no_example,
    )
    if args.rescore:
        print(json.dumps(rescore(args.rescore, options)["total"], indent=1))
        return
    if args.server is None or args.model is None:
        parser.error("--server and --model are needed to run a model")
    files = args.gold or sorted(GOLD.glob("*.tsv"))
    results: dict[str, object] = {
        "model": args.model.name,
        "threads": args.threads,
        "device": args.device or "cpu",
        "window": args.window,
        "context_lines": args.context_lines,
        "example": options.example,
        "sampling": args.sampling,
        "thinking": args.thinking,
        "load_average_before": os.getloadavg(),
    }
    start = time.monotonic()
    config = judge_config(
        args.server,
        args.model,
        threads=args.threads,
        device=args.device,
        context=args.context,
        reasoning_budget=args.thinking or None,
    )
    with LlamaModel(
        config,
        thinking=args.thinking > 0,
        sampling=LIQUID_SAMPLING if args.sampling == "liquid" else GREEDY,
    ) as server:
        results["load_seconds"] = round(time.monotonic() - start, 1)
        books: dict[str, dict[str, object]] = {}
        for path in files:
            gold = read_gold(path)
            stats = Stats()
            began = time.monotonic()
            try:
                verdicts = judge_lines(gold.lines, server, options, stats)
            except JudgeStopped as error:
                print(f"!! {gold.name}: {error}")
                verdicts = error.verdicts
            seconds = time.monotonic() - began
            model = labels_from(len(gold.lines), verdicts)
            final = guarded(gold.lines, verdicts, options)
            result: dict[str, object] = {
                "lines": len(gold.lines),
                "gold": {label: gold.labels.count(label) for label in (KEEP, DROP, START, EITHER)},
                "model": score(gold, model),
                "guarded": score(gold, final),
                "seconds": round(seconds, 1),
                "seconds_per_line": round(seconds / len(gold.lines), 3),
                "requests": stats.requests,
                "lines_asked": stats.lines_asked,
                "failed_requests": stats.failed_requests,
                "timeouts": stats.timeouts,
                "errors": stats.errors,
                "prompt_tokens": stats.prompt_tokens,
                "generated_tokens": stats.generated_tokens,
                "prompt_tok_per_s": round(stats.prompt_speed or 0, 1),
                "gen_tok_per_s": round(stats.generate_speed or 0, 1),
                "model_labels": model,  # unguarded, to re-score with other guards
            }
            books[gold.name] = result
            shown = {k: v for k, v in result.items() if k != "model_labels"}
            print(f"== {gold.name}: {json.dumps(shown, ensure_ascii=False)}", flush=True)
            if not args.quiet:
                for i, (e, m, g) in enumerate(zip(gold.labels, model, final, strict=True)):
                    if e != EITHER and (e != m or e != g):
                        line = gold.lines[i][:80]
                        print(f"   [{i + 1}] gold {e}, model {m}, final {g}: {line!r}")
        results["peak_rss_mb"] = round(peak_rss_mb(server.pid), 0)
        results["load_average_after"] = os.getloadavg()
        results["total"] = {"model": total(books, "model"), "guarded": total(books, "guarded")}
        results["books"] = books
    summary = {k: v for k, v in results.items() if k != "books"}
    print(json.dumps(summary, ensure_ascii=False))
    if args.out:
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
