import asyncio
import json
import random
import sys
from pathlib import Path

import httpx
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from promptverdict.cache import Cache
from promptverdict.cli import app
from promptverdict.config import Case, Check, EvalConfig, ModelConfig, load_config
from promptverdict.providers import OpenAICompatibleProvider, ProviderError
from promptverdict.report import to_markdown
from promptverdict.runner import Runner, Verdict
from promptverdict.scorers import passes, run_check
from promptverdict.stats import bootstrap_interval, fisher_drop_p_value, wilson_interval

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "support_bot"
sys.path.insert(0, str(ROOT / "benchmark"))
from run_benchmark import apply_change  # noqa: E402

# ---------- scorers ----------


@pytest.mark.parametrize(
    ("check", "output", "expected"),
    [
        ({"type": "contains_any", "values": ["5 days"]}, "Within 5  DAYS.", True),
        ({"type": "contains_any", "values": ["5 days"]}, "Within 15 days.", False),
        ({"type": "contains_any", "values": ["5%"]}, "You get 5% back", True),
        ({"type": "not_contains", "values": ["refund"]}, "No Refund", False),
        ({"type": "exact", "value": "yes"}, " Yes ", True),
        ({"type": "regex", "value": r"\d{4}"}, "Rs 5000", True),
    ],
)
def test_checks(check, output, expected):
    assert run_check(Check(**check), output) is expected


def test_json_schema_check():
    check = Check(type="json_schema", json_schema={"type": "object", "required": ["city"]})
    assert run_check(check, '{"city": "Pune"}')
    assert not run_check(check, '{"town": "Pune"}')
    assert not run_check(check, "not json")


def test_every_check_must_pass():
    case = Case(
        id="a",
        input="q",
        checks=[
            {"type": "contains_any", "values": ["yes"]},
            {"type": "not_contains", "values": ["no"]},
        ],
    )
    assert passes(case, "yes")
    assert not passes(case, "yes and no")


# ---------- config ----------


def test_config_rejects_typos_and_duplicates():
    case = {"id": "a", "input": "q", "checks": [{"type": "exact", "value": "x"}]}
    with pytest.raises(ValidationError, match="duplicate case ids"):
        EvalConfig(cases=[case, case])
    with pytest.raises(ValidationError):
        EvalConfig(cases=[case], settings={"repeat": 5})
    with pytest.raises(ValidationError, match="invalid regex"):
        Check(type="regex", value="(")


# ---------- statistics ----------


def test_fisher_matches_hand_calculation():
    # 6/6 against 0/6: only 1 of the C(12, 6) = 924 arrangements is this extreme.
    assert fisher_drop_p_value(6, 6, 0, 6) == pytest.approx(1 / 924)
    assert fisher_drop_p_value(3, 6, 3, 6) > 0.5
    assert fisher_drop_p_value(6, 6, 6, 6) == 1


def test_bootstrap_interval():
    assert bootstrap_interval([0.0] * 30) == (0, 0)
    low, high = bootstrap_interval([-0.5, -0.3, -0.4, -0.6] * 10)
    assert low < -0.45 < high < 0


def test_wilson_interval():
    low, high = wilson_interval(0, 30)
    assert low == 0
    assert high == pytest.approx(0.1135, abs=0.001)


# ---------- runner ----------


class CoinProvider:
    """Answers correctly with a chosen probability per prompt and question."""

    def __init__(self, rates, seed=0):
        self.rates, self.random = rates, random.Random(seed)

    async def generate(self, prompt, user_input, sample):
        return "good" if self.random.random() < self.rates(prompt, user_input) else "bad"

    async def close(self):
        pass


def coin_config(n=50, **settings):
    checks = [{"type": "exact", "value": "good"}]
    cases = [{"id": f"c{i}", "input": f"q{i}", "checks": checks} for i in range(n)]
    return EvalConfig(cases=cases, settings=settings)


def compare(config, rates, seed=0):
    runner = Runner(config, CoinProvider(rates, seed), Cache(":memory:"))
    return asyncio.run(runner.compare("old", "new"))


def test_large_drop_is_a_regression():
    result = compare(coin_config(), lambda p, q: 0.95 if p == "old" else 0.6)
    assert result.verdict is Verdict.REGRESSION
    assert result.interval[1] < 0


def test_one_broken_case_out_of_fifty_is_found():
    result = compare(coin_config(), lambda p, q: 0.0 if (p, q) == ("new", "q7") else 1.0)
    assert result.verdict is Verdict.REGRESSION
    assert [c.case.id for c in result.cases if c.confirmed_broken] == ["c7"]


def test_no_change_passes_and_small_suites_cannot():
    assert compare(coin_config(), lambda p, q: 1.0).verdict is Verdict.NO_REGRESSION
    assert compare(coin_config(n=5), lambda p, q: 1.0).verdict is Verdict.INCONCLUSIVE


def test_noisy_unchanged_suite_is_not_a_false_pass():
    result = compare(coin_config(n=20, repeats=1), lambda p, q: 0.5, seed=3)
    assert result.verdict is Verdict.INCONCLUSIVE


def test_false_alarm_rate_is_controlled():
    """Two equally good prompts, 200 times. The target is 5%; allow for chance."""
    alarms = sum(
        compare(coin_config(), lambda p, q: 0.9, seed=s).verdict is Verdict.REGRESSION
        for s in range(200)
    )
    assert alarms / 200 <= 0.09


def test_cache_avoids_repeat_calls(tmp_path):
    config = coin_config()
    for expected in (300, 0):
        cache = Cache(tmp_path / "cache.db")
        runner = Runner(config, CoinProvider(lambda p, q: 1.0), cache)
        asyncio.run(runner.compare("old", "new"))
        cache.close()
        assert runner.calls == expected


def test_report_neutralises_model_output():
    result = compare(coin_config(), lambda p, q: 1.0 if p == "old" else 0.0)
    result.cases[0].candidate_outputs[0] = "a | b `x` @someone\n<img src=x>"
    result.cases = result.cases[:1]
    row = to_markdown(result, "m").splitlines()[-1]
    assert "`a \\| b 'x' @someone <img src=x>`" in row


# ---------- provider ----------


def call_provider(handler, **kwargs):
    async def main():
        provider = OpenAICompatibleProvider(
            ModelConfig(), transport=httpx.MockTransport(handler), backoff_seconds=0, **kwargs
        )
        try:
            return await provider.generate("be brief", "hi", 0)
        finally:
            await provider.close()

    return asyncio.run(main())


def test_provider_retries_then_succeeds():
    requests = []

    def handler(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    assert call_provider(handler) == "hello"
    assert str(requests[1].url) == "http://localhost:11434/v1/chat/completions"
    assert json.loads(requests[1].content)["messages"][0] == {
        "role": "system",
        "content": "be brief",
    }


def test_provider_errors_are_raised_not_scored():
    with pytest.raises(ProviderError, match="404"):
        call_provider(lambda r: httpx.Response(404, text="model not found"))
    with pytest.raises(ProviderError, match="after 2 attempts"):
        call_provider(lambda r: httpx.Response(500), max_attempts=2)


# ---------- example, benchmark and CLI ----------


def test_benchmark_changes_all_apply():
    baseline = (EXAMPLE / "prompts" / "baseline.txt").read_text(encoding="utf-8")
    changes = yaml.safe_load((ROOT / "benchmark" / "changes.yaml").read_text(encoding="utf-8"))
    assert len(load_config(EXAMPLE / "eval.yaml").cases) == 50
    assert len(changes["harmful"]) == len(changes["harmless"]) == 30
    edited = [apply_change(baseline, c) for group in changes.values() for c in group]
    assert len(set(edited)) == 60


@pytest.mark.parametrize(("candidate", "code"), [("good_edit", 0), ("bad_edit", 1)])
def test_cli_exit_codes(tmp_path, candidate, code):
    prompts = EXAMPLE / "prompts"
    args = ["compare", str(prompts / "baseline.txt"), str(prompts / f"{candidate}.txt")]
    args += ["-c", str(EXAMPLE / "eval.yaml"), "--mock", "--cache", str(tmp_path / "c.db")]
    args += ["--json", str(tmp_path / "out.json")]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == code, result.output
    assert len(json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["cases"]) == 50


def test_cli_reports_bad_config(tmp_path):
    config = tmp_path / "eval.yaml"
    config.write_text("cases: []", encoding="utf-8")
    prompt = str(EXAMPLE / "prompts" / "baseline.txt")
    result = CliRunner().invoke(app, ["run", prompt, "-c", str(config)])
    assert result.exit_code == 2
