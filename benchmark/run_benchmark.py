"""Measure how often promptverdict is right on 60 prompt changes with known answers.

Two simple gates are scored on the first sample of each case, for comparison:
  any-drop:  alarm if the new pass rate is lower than the old one
  threshold: alarm if the new pass rate is below a fixed value

The run can be stopped and restarted; finished model calls are cached.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

import yaml

from promptverdict.cache import Cache
from promptverdict.config import load_config
from promptverdict.providers import ProviderError, make_provider
from promptverdict.runner import Runner, Verdict
from promptverdict.stats import wilson_interval

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "support_bot"


def apply_change(prompt: str, change: dict) -> str:
    """Apply one entry of changes.yaml. A change that does nothing is an error."""
    original = prompt
    for edit in change.get("edits", []):
        if prompt.count(edit["find"]) != 1:
            raise ValueError(f"{change['id']}: {edit['find']!r} must occur exactly once")
        prompt = prompt.replace(edit["find"], edit["replace"])

    if "drop_facts" in change or "shuffle_facts" in change:
        lines = prompt.splitlines()
        facts = [line for line in lines if line.startswith("- ")]
        rest = [line for line in lines if not line.startswith("- ")]
        drop = change.get("drop_facts", {})
        facts = facts[drop.get("first", 0) : len(facts) - drop.get("last", 0)]
        if "shuffle_facts" in change:
            random.Random(change["shuffle_facts"]).shuffle(facts)
        prompt = "\n".join(rest + facts) + "\n"

    prompt = change.get("prepend", "") + prompt + change.get("append", "")
    if prompt == original:
        raise ValueError(f"{change['id']} does not change the prompt")
    return prompt


async def run(args: argparse.Namespace) -> list[dict]:
    config = load_config(args.config)
    if args.mock:
        config.model.provider = config.model.name = "mock"
    if args.model:
        config.model.name = args.model
    baseline = (EXAMPLE / "prompts" / "baseline.txt").read_text(encoding="utf-8")
    changes = yaml.safe_load((ROOT / "benchmark" / "changes.yaml").read_text(encoding="utf-8"))

    cache, provider = Cache(args.cache), make_provider(config.model)
    runner = Runner(config, provider, cache)
    rows = []
    try:
        for label in ("harmful", "harmless"):
            for change in changes[label][: args.limit]:
                result = await runner.compare(baseline, apply_change(baseline, change))
                first_base = sum(c.baseline[0] for c in result.cases) / len(result.cases)
                first_cand = sum(c.candidate[0] for c in result.cases) / len(result.cases)
                rows.append(
                    {
                        "id": change["id"],
                        "label": label,
                        "verdict": result.verdict.value,
                        "difference": round(result.difference, 4),
                        "promptverdict": result.verdict is Verdict.REGRESSION,
                        "any-drop": first_cand < first_base,
                        "threshold": first_cand < args.threshold,
                    }
                )
                print(
                    f"{change['id']:28} {label:9} {result.difference:+7.1%}  "
                    f"{result.verdict.value}",
                    flush=True,
                )
    finally:
        await provider.close()
        cache.close()
    return rows


def summarise(rows: list[dict], model: str, threshold: float) -> str:
    def cell(method: str, label: str) -> str:
        group = [r for r in rows if r["label"] == label]
        hits = sum(r[method] for r in group)
        low, high = wilson_interval(hits, len(group))
        return f"{hits}/{len(group)} ({low:.0%} to {high:.0%})"

    names = {
        "promptverdict": "promptverdict",
        "any-drop": "Fail on any drop, 1 sample",
        "threshold": f"Fail below {threshold:.0%}, 1 sample",
    }
    unsure = {
        label: sum(r["label"] == label and r["verdict"] == Verdict.INCONCLUSIVE.value for r in rows)
        for label in ("harmful", "harmless")
    }
    lines = [
        f"## Benchmark results, model `{model}`",
        "",
        "| Method | Regressions caught (higher is better) | False alarms (lower is better) |",
        "|---|---|---|",
    ]
    lines += [
        f"| {name} | {cell(method, 'harmful')} | {cell(method, 'harmless')} |"
        for method, name in names.items()
    ]
    lines += [
        "",
        "Brackets show 95% Wilson intervals. They are approximate, because every comparison "
        "shares the same baseline answers.",
        "",
        f"promptverdict said 'not enough evidence' on {unsure['harmful']} harmful and "
        f"{unsure['harmless']} harmless changes. These count as no alarm.",
    ]
    if model == "mock":
        lines += ["", "**Mock model: this only checks that the code runs. Do not quote it.**"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXAMPLE / "eval.yaml")
    parser.add_argument("--cache", type=Path, default=ROOT / ".promptverdict" / "benchmark.db")
    parser.add_argument("--model", help="override the model name in the config")
    parser.add_argument("--mock", action="store_true", help="fake offline model")
    parser.add_argument("--limit", type=int, help="only the first N changes of each kind")
    parser.add_argument("--threshold", type=float, default=0.9)
    args = parser.parse_args()
    if args.mock and args.model:
        parser.error("use either --mock or --model")

    try:
        rows = asyncio.run(run(args))
    except ProviderError as exc:
        print(f"Model error: {exc}\nProgress is cached; run the same command again.")
        sys.exit(2)
    model = "mock" if args.mock else args.model or load_config(args.config).model.name
    summary = summarise(rows, model, args.threshold)
    folder = ROOT / "benchmark" / "results"
    folder.mkdir(exist_ok=True)
    name = "".join(c if c.isalnum() or c in ".-" else "_" for c in model)
    (folder / f"{name}.md").write_text(summary, encoding="utf-8")
    (folder / f"{name}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("\n" + summary)


if __name__ == "__main__":
    main()
