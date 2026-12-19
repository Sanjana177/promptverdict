## Benchmark results, model `mock`

| Method | Regressions caught (higher is better) | False alarms (lower is better) |
|---|---|---|
| promptverdict | 26/30 (70% to 95%) | 0/30 (0% to 11%) |
| Fail on any drop, 1 sample | 17/30 (39% to 73%) | 3/30 (3% to 26%) |
| Fail below 90%, 1 sample | 13/30 (27% to 61%) | 2/30 (2% to 21%) |

Brackets show 95% Wilson intervals. They are approximate, because every comparison shares the same baseline answers.

promptverdict said 'not enough evidence' on 2 harmful and 16 harmless changes. These count as no alarm.

**Mock model: this only checks that the code runs. Do not quote it.**
