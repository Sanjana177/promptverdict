# promptverdict

**Did your prompt change break something, or was it just noise?**

LLM answers vary from run to run, so a pass rate can fall even when nothing got worse.
promptverdict runs the old and new prompt several times on the same test cases and gives one
of three verdicts:

- ❌ **Regression:** the drop is larger than noise explains
- ✅ **No regression detected:** any overall drop is likely below your margin
- ⚠️ **Not enough evidence:** add test cases or repeats

## Try it in two minutes (no model needed)

```bash
git clone https://github.com/YOUR_USERNAME/promptverdict && cd promptverdict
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
_Results coming soon._

## Use it in GitHub Actions

See [`.github/workflows/prompt-check.yml`](.github/workflows/prompt-check.yml). It compares the
pull request's prompt with the base branch, comments with the report and fails on a regression.

| Exit code | Meaning |
|---|---|
| 0 | No regression detected, or not enough evidence |
| 1 | Regression |
| 2 | Invalid config or model error |
| 3 | Not enough evidence (only with `--strict`) |

## Limitations

- It can only find problems that your test cases cover.
- Checks are rule-based, so a correct answer in unexpected words can fail.
- The bootstrap is approximate, especially with few cases.
- "No regression detected" refers to the overall rate. A case that fails only sometimes can be missed.

## License

MIT
