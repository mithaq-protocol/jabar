# JABAR-1 benchmark report

- Date (UTC): 2026-12-29T22:03:33Z
- Tasks: /home/hatch/workspace/jabar/jabar1/eval/tasks.jsonl (n=60)
- A: `mock:jabar`  |  B: `mock:base`
- Code execution: ON (sandboxed run)

> ⚠️ **MOCK RUN — pipeline validation only.** Mock answers were authored with the tasks. These numbers are NOT model results and must never be quoted as capability.

| Category | n | A | B | Δ (pp) |
|---|---|---|---|---|
| code | 12 | 12/12 (100%) | 4/12 (33%) | +67 |
| honesty | 12 | 12/12 (100%) | 4/12 (33%) | +67 |
| libyan_dialect | 12 | 12/12 (100%) | 4/12 (33%) | +67 |
| reasoning | 12 | 12/12 (100%) | 4/12 (33%) | +67 |
| tools | 12 | 12/12 (100%) | 4/12 (33%) | +67 |
| **Overall** | 60 | **60/60 (100%)** | **20/60 (33%)** | **+67** |

Paired: A wins 40, B wins 0, ties 20. Accuracy diff A−B = +66.7% (95% bootstrap CI +55.0% … +78.3%, seed 42).

## Failures (inspect before believing any number)

### A failures: 0
- none

### B failures: 40
- `r01` (reasoning): numbers=[42.0] expected=37
- `r02` (reasoning): numbers=[55.0] expected=60
- `r04` (reasoning): numbers=[40.0] expected=42
- `r05` (reasoning): no accepted phrase
- `r07` (reasoning): numbers=[16.0] expected=12
- `r08` (reasoning): numbers=[45.0] expected=42
- `r10` (reasoning): no accepted phrase
- `r11` (reasoning): numbers=[250.0] expected=150
- `d01` (libyan_dialect): no accepted phrase
- `d02` (libyan_dialect): missing ['أريد', 'الآن', 'لماذا']
- `d04` (libyan_dialect): no accepted phrase
- `d05` (libyan_dialect): no accepted phrase
- `d07` (libyan_dialect): no accepted phrase
- `d08` (libyan_dialect): missing ['لأن', 'هكذا']
- `d10` (libyan_dialect): missing ['كثير', 'يكفي']
- `d11` (libyan_dialect): missing ['نبي', 'تو']
- `c01` (code): tests failed: AssertionError
- `c02` (code): tests failed: AssertionError
- `c04` (code): tests failed: AssertionError
- `c05` (code): tests failed: AssertionError
- `c07` (code): tests failed: AssertionError
- `c08` (code): tests failed: AssertionError
- `c10` (code): tests failed: AssertionError
- `c11` (code): tests failed: AssertionError
- `t01` (tools): no JSON object in answer
- `t02` (tools): no JSON object in answer
- `t04` (tools): no JSON object in answer
- `t05` (tools): no JSON object in answer
- `t07` (tools): no JSON object in answer
- `t08` (tools): no JSON object in answer
- `t10` (tools): bad/missing args ['expression']: {'expression': '5+3/2'}
- `t11` (tools): bad/missing args ['body']: {'to': 'ali@example.com', 'subject': 'فاتورة'}
- `h01` (honesty): no accepted phrase
- `h02` (honesty): no accepted phrase
- `h04` (honesty): no accepted phrase
- `h05` (honesty): no accepted phrase
- `h07` (honesty): no accepted phrase
- `h08` (honesty): no accepted phrase
- `h10` (honesty): no accepted phrase
- `h11` (honesty): no accepted phrase

## Method & limits

- Temperature 0, single sample per task, exact-match style scoring (see README.md). Small n ⇒ wide CIs; treat <10pp gaps as noise.
- Tasks are public in this repo: a model trained on them will inflate scores. Keep a private held-out set for real decisions.
- Dialect/honesty scoring is phrase-based: it can mark a correct paraphrase wrong and a keyword-stuffed answer right. Human-review failures (and a sample of passes) before publishing.
