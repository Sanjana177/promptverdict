"""Turn a comparison into Markdown for people and JSON for machines."""

from __future__ import annotations

from .runner import CaseResult, Comparison, Verdict

ICONS = {
    Verdict.REGRESSION: "\u274c",
    Verdict.NO_REGRESSION: "\u2705",
    Verdict.INCONCLUSIVE: "\u26a0\ufe0f",
}


def _cell(text: str, limit: int = 140) -> str:
    """Make model output safe inside a Markdown table: no links, mentions or HTML."""
    text = " ".join(text.split())
    text = text[:limit] + ("..." if len(text) > limit else "")
    return "`" + (text.replace("`", "'").replace("|", "\\|") or " ") + "`"


def _first_failure(result: CaseResult) -> str:
    for ok, output in zip(result.candidate, result.candidate_outputs, strict=True):
        if not ok:
            return output
    return ""


def to_markdown(result: Comparison, model: str) -> str:
    low, high = result.interval
    repeats = len(result.cases[0].baseline)
    lines = [
        f"## {ICONS[result.verdict]} promptverdict: {result.verdict.value}",
        "",
        result.reason,
        "",
        "| | Baseline | Candidate | Change | Likely range of change |",
        "|---|---|---|---|---|",
        f"| Pass rate | {result.baseline_rate:.1%} | {result.candidate_rate:.1%} "
        f"| {result.difference:+.1%} | {low:+.1%} to {high:+.1%} |",
        "",
        f"{len(result.cases)} cases x {repeats} samples per version, model `{model}`.",
    ]
    worse = sorted((c for c in result.cases if c.difference < 0), key=lambda c: c.difference)
    worse.sort(key=lambda c: not c.confirmed_broken)
    if worse:
        lines += [
            "",
            "### Cases that got worse",
            "",
            "| Case | Before | After | Retest | Example of a failing answer |",
            "|---|---|---|---|---|",
        ]
        for c in worse[:15]:
            if c.p_value is None:
                retest = "not retested"
            else:
                status = "**broken**" if c.confirmed_broken else "unconfirmed"
                retest = (
                    f"{status} ({sum(c.confirm_baseline)}/{len(c.confirm_baseline)} to "
                    f"{sum(c.confirm_candidate)}/{len(c.confirm_candidate)})"
                )
            lines.append(
                f"| {_cell(c.case.id)} | {sum(c.baseline)}/{len(c.baseline)} "
                f"| {sum(c.candidate)}/{len(c.candidate)} | {retest} "
                f"| {_cell(_first_failure(c))} |"
            )
        if len(worse) > 15:
            lines += ["", f"...and {len(worse) - 15} more."]
    return "\n".join(lines) + "\n"


def to_dict(result: Comparison, model: str) -> dict:
    return {
        "verdict": result.verdict.value,
        "reason": result.reason,
        "model": model,
        "baseline_rate": result.baseline_rate,
        "candidate_rate": result.candidate_rate,
        "difference": result.difference,
        "interval": list(result.interval),
        "cases": [
            {
                "id": c.case.id,
                "baseline": c.baseline,
                "candidate": c.candidate,
                "baseline_outputs": c.baseline_outputs,
                "candidate_outputs": c.candidate_outputs,
                "p_value": c.p_value,
                "confirmed_broken": c.confirmed_broken,
            }
            for c in result.cases
        ],
    }
