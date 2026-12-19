## Benchmark results, model `llama3.2:3b`

| Method | Regressions caught (higher is better) | False alarms (lower is better) |
|---|---|---|
| promptverdict | 2/2 (34% to 100%) | 0/2 (0% to 66%) |
| Fail on any drop, 1 sample | 1/2 (9% to 91%) | 0/2 (0% to 66%) |
| Fail below 90%, 1 sample | 0/2 (0% to 66%) | 0/2 (0% to 66%) |

Brackets show 95% Wilson intervals. They are approximate, because every comparison shares the same baseline answers.

promptverdict said 'not enough evidence' on 0 harmful and 0 harmless changes. These count as no alarm.
