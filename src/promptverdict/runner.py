"""Run both prompt versions and reach a verdict."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum

from .cache import Cache
from .config import Case, EvalConfig
from .providers import Provider
from .scorers import passes
from .stats import bootstrap_interval, fisher_drop_p_value


class Verdict(str, Enum):
    REGRESSION = "REGRESSION"
    NO_REGRESSION = "NO REGRESSION DETECTED"
    INCONCLUSIVE = "NOT ENOUGH EVIDENCE"


@dataclass
class CaseResult:
    case: Case
    baseline: list[bool]
    candidate: list[bool]
    baseline_outputs: list[str]
    candidate_outputs: list[str]
    # Filled in only for suspicious cases.
    confirm_baseline: list[bool] = field(default_factory=list)
    confirm_candidate: list[bool] = field(default_factory=list)
    p_value: float | None = None
    confirmed_broken: bool = False

    @property
    def baseline_rate(self) -> float:
        return sum(self.baseline) / len(self.baseline)

    @property
    def candidate_rate(self) -> float:
        return sum(self.candidate) / len(self.candidate)

    @property
    def difference(self) -> float:
        return self.candidate_rate - self.baseline_rate


@dataclass
class Comparison:
    verdict: Verdict
    reason: str
    cases: list[CaseResult]
    interval: tuple[float, float]

    @property
    def baseline_rate(self) -> float:
        return sum(c.baseline_rate for c in self.cases) / len(self.cases)

    @property
    def candidate_rate(self) -> float:
        return sum(c.candidate_rate for c in self.cases) / len(self.cases)

    @property
    def difference(self) -> float:
        return self.candidate_rate - self.baseline_rate


class Runner:
    def __init__(self, config: EvalConfig, provider: Provider, cache: Cache) -> None:
        self.config = config
        self.provider = provider
        self.cache = cache
        self.limit = asyncio.Semaphore(config.settings.concurrency)
        self.calls = 0

    async def answer(self, prompt: str, case: Case, sample: int) -> str:
        key = Cache.key(self.config.model, prompt, case.input, sample)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        async with self.limit:
            output = await self.provider.generate(prompt, case.input, sample)
        self.calls += 1
        self.cache.put(key, output)
        return output

    async def sample_all(
        self, prompt: str, cases: list[Case], samples: range
    ) -> dict[str, list[str]]:
        """Return the raw outputs, grouped by case id."""
        # A TaskGroup would be neater, but needs Python 3.11.
        tasks = [
            asyncio.create_task(self.answer(prompt, case, sample))
            for case in cases
            for sample in samples
        ]
        try:
            flat = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        size = len(samples)
        return {case.id: flat[i * size : (i + 1) * size] for i, case in enumerate(cases)}

    async def compare(self, baseline_prompt: str, candidate_prompt: str) -> Comparison:
        settings = self.config.settings
        cases = self.config.cases

        # Stage 1: every case, a few samples each.
        screen = range(settings.repeats)
        base = await self.sample_all(baseline_prompt, cases, screen)
        cand = await self.sample_all(candidate_prompt, cases, screen)
        results = [
            CaseResult(
                case=case,
                baseline=[passes(case, out) for out in base[case.id]],
                candidate=[passes(case, out) for out in cand[case.id]],
                baseline_outputs=base[case.id],
                candidate_outputs=cand[case.id],
            )
            for case in cases
        ]

        # Stage 2: retest the cases that look broken, using FRESH samples. Reusing the
        # stage 1 samples would be unfair, because we picked the cases for looking bad.
        suspects = sorted(
            (r for r in results if r.difference <= -0.5), key=lambda r: (r.difference, r.case.id)
        )[: settings.max_suspects]
        if suspects:
            await self._confirm(baseline_prompt, candidate_prompt, suspects)

        return self._decide(results)

    async def _confirm(
        self, baseline_prompt: str, candidate_prompt: str, suspects: list[CaseResult]
    ) -> None:
        settings = self.config.settings
        fresh = range(settings.repeats, settings.repeats + settings.confirm_repeats)
        cases = [r.case for r in suspects]
        base = await self.sample_all(baseline_prompt, cases, fresh)
        cand = await self.sample_all(candidate_prompt, cases, fresh)
        # Bonferroni: testing more cases gives chance more opportunities to fool us,
        # so each test must clear a stricter bar.
        threshold = settings.alpha / 2 / len(suspects)
        for r in suspects:
            r.confirm_baseline = [passes(r.case, out) for out in base[r.case.id]]
            r.confirm_candidate = [passes(r.case, out) for out in cand[r.case.id]]
            r.p_value = fisher_drop_p_value(
                sum(r.confirm_baseline), len(fresh), sum(r.confirm_candidate), len(fresh)
            )
            r.confirmed_broken = r.p_value <= threshold

    def _decide(self, results: list[CaseResult]) -> Comparison:
        settings = self.config.settings
        # The two ways to raise an alarm share the false-alarm budget: alpha/2 for the
        # upper end of this two-sided interval, alpha/2 for the confirmed cases above.
        low, high = bootstrap_interval([r.difference for r in results], settings.alpha)
        broken = [r for r in results if r.confirmed_broken]

        if high < 0:
            verdict, reason = Verdict.REGRESSION, "The overall pass rate dropped beyond noise."
        elif broken:
            names = ", ".join(r.case.id for r in broken)
            verdict, reason = Verdict.REGRESSION, f"Confirmed broken on fresh samples: {names}."
        elif len(results) < settings.min_cases:
            verdict = Verdict.INCONCLUSIVE
            reason = f"Only {len(results)} cases; at least {settings.min_cases} are needed to pass."
        elif low > -settings.margin:
            verdict = Verdict.NO_REGRESSION
            reason = f"Any overall drop is likely smaller than {settings.margin:.0%}."
        else:
            verdict = Verdict.INCONCLUSIVE
            reason = (
                f"A drop of {settings.margin:.0%} or more can't be ruled out. "
                "Add test cases or repeats."
            )
        return Comparison(verdict=verdict, reason=reason, cases=results, interval=(low, high))
