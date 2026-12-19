# promptverdict
**PromptVerdict — Statistical Regression Testing for LLM Prompts**

PromptVerdict is an open-source Python tool designed to detect performance regressions in Large Language Model (LLM) applications.

Unlike traditional software, LLMs can produce different responses to the same input. This makes it difficult to determine whether a prompt modification has genuinely reduced performance or whether the difference is simply due to random variation.

PromptVerdict addresses this challenge by evaluating baseline and modified prompts across multiple test cases, applying statistical methods to distinguish meaningful regressions from normal variability.

**Key Features**
- Automated comparison of baseline and modified LLM prompts.
- Statistical regression detection using bootstrap confidence intervals and Fisher's exact test.
- Support for local LLMs through Ollama and compatible hosted APIs.
- Automated regression checks using GitHub Actions.
- Detailed evaluation reports with case-level results.
- Support for reproducible testing using mock models.
- Integration into CI/CD workflows to detect regressions before merging changes.

**Did your prompt change break something, or was it just noise?**

LLM answers vary from run to run, so a pass rate can fall even when nothing got worse.
promptverdict runs the old and new prompt several times on the same test cases and gives one
of three verdicts:

- ❌ **Regression:** the drop is larger than noise explains
- ✅ **No regression detected:** any overall drop is likely below your margin
- ⚠️ **Not enough evidence:** add test cases or repeats

## Try it in two minutes (no model needed)

```bash
git clone https://github.com/Sanjana177/promptverdict.git
cd promptverdict
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

promptverdict compare examples/support_bot/prompts/baseline.txt examples/support_bot/prompts/bad_edit.txt -c examples/support_bot/eval.yaml --mock
```

`bad_edit.txt` is a friendly rewrite that accidentally loses the warranty facts. `--mock` uses a
simple fake model. Remove it to use a real one through [Ollama](https://ollama.com):

```bash
ollama pull llama3.2:3b
```

For a hosted API that uses the OpenAI request format, set `base_url`, `name` and `api_key_env`
in the YAML file.

## Write a test

```yaml
cases:
  - id: refund-time
    input: How long do refunds take?
    checks:
      - type: contains_any
        values: ["5 days", "five days"]
```

Available checks: `contains_any`, `not_contains`, `exact`, `regex`, `json_schema`.

## How it decides

```mermaid
flowchart LR
  A[Old and new prompt] --> B[Run every case, 3 samples each]
  B --> C[Bootstrap interval for the overall change]
  B --> D[Pick cases that look broken]
  D --> E[Retest on 6 fresh samples, Fisher exact test]
  C --> F{Verdict}
  E --> F
```

Two checks share a 5% false-alarm target:

1. **Overall:** a paired bootstrap over test cases finds broad drops.
2. **Per case:** cases that look broken are retested on fresh samples, with a Bonferroni
   correction. This finds a single broken case that an average would hide.

Model errors stop the run. They are never counted as wrong answers.

## Benchmark

The benchmark applies 30 harmful and 30 harmless prompt changes with known answers, and compares
promptverdict with two simple pass-rate gates.

<!-- Run `python benchmark/run_benchmark.py` with a REAL model and paste the table here. -->
### Benchmark Results — Llama 3.2 (3B)

PromptVerdict was evaluated using the Llama 3.2 3B language model to assess its ability to detect prompt regressions while minimizing false alarms.

| Method | Regressions Detected | False Alarms |
|---|---|---|
| **PromptVerdict** | **2/2 (100%)** | **0/2 (0%)** |
| Fail on any drop | 1/2 (50%) | 0/2 (0%) |
| Fail below 90% | 0/2 (0%) | 0/2 (0%) |

**Key Observations:**

- PromptVerdict successfully identified both harmful prompt modifications in this benchmark.
- No false alarms were observed across the two harmless modifications.
- The simple pass-rate methods detected fewer regressions.
- The benchmark demonstrates the potential of statistical testing to distinguish meaningful prompt regressions from normal LLM response variability.

**Limitations:** These results are based on only two harmful and two harmless changes. Larger evaluations are required to establish reliable performance estimates.

The complete benchmark report is available in [`benchmark/results/llama3.2_3b.md`](benchmark/results/llama3.2_3b.md).

## Use it in GitHub Actions

See [`.github/workflows/prompt-check.yml`](.github/workflows/prompt-check.yml). It compares the
pull request's prompt with the base branch, comments with the report and fails on a regression.

| Exit code | Meaning |
|---|---|
| 0 | No regression detected, or not enough evidence |
| 1 | Regression |
| 2 | Invalid config or model error |
| 3 | Not enough evidence (only with `--strict`) |

### GitHub Actions — Live Regression Detection Demo

PromptVerdict was tested in a GitHub Actions CI/CD workflow to demonstrate automated regression detection during pull requests.

**Demonstration workflow:**

1. Created a separate Git branch named `friendlier-prompt`.
2. Introduced a modified prompt that removed important warranty information.
3. Opened a pull request to compare the modified prompt against the baseline.
4. GitHub Actions automatically executed PromptVerdict using Llama 3.2 3B.
5. PromptVerdict detected a statistically significant performance regression and posted a detailed report directly on the pull request.
6. The experimental pull request was closed without merging the regression into the main branch.

**Observed Results**

| Metric | Result |
|---|---|
| Baseline pass rate | 98.7% |
| Modified prompt pass rate | 84.7% |
| Performance change | -14.0 percentage points |
| Reported likely range of change | -24.7 to -5.3 percentage points |
| Test cases | 50 |
| Samples per version | 3 |
| Model | Llama 3.2 3B |
| Final verdict | REGRESSION DETECTED |

This demonstration shows how PromptVerdict can identify harmful prompt changes and report them automatically during code review.

**[View the GitHub Actions demonstration](https://github.com/Sanjana177/promptverdict/pull/1)**

*Note: The pull request was intentionally closed without merging because it was created to test regression detection.*

## Limitations

- It can only find problems that your test cases cover.
- Checks are rule-based, so a correct answer in unexpected words can fail.
- The bootstrap is approximate, especially with few cases.
- "No regression detected" refers to the overall rate. A case that fails only sometimes can be missed.

## License

MIT
