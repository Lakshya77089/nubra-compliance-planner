# RAGAS re-score of `reports/eval_final`

Judge: `gemini-flash-lite`. 22 answers, 0 with a failed judge call.

| Metric | Mean |
|---|---|
| Faithfulness (step wording supported by the contexts) | 0.88 |
| Context recall, answerable scenarios | 0.88 |
| Context recall, all (unsettled have no supporting context by design) | 0.85 |

| Category | n | Faithfulness | Context recall |
|---|---|---|---|
| allowed | 6 | 0.92 | 0.88 |
| amended | 5 | 0.89 | 0.70 |
| not_allowed | 7 | 0.82 | 1.00 |
| unsettled | 4 | 0.91 | 0.75 |

| Scenario | Run | Category | Faithfulness | Context recall | Our quality | Our hallucination |
|---|---|---|---|---|---|---|
| s01 | 0 | allowed | 1.00 | 0.80 | 0.78 | 0.00 |
| s02 | 0 | allowed | 1.00 | 1.00 | 1.00 | 0.00 |
| s03 | 0 | not_allowed | 0.81 | 1.00 | 0.84 | 0.00 |
| s04 | 0 | amended | 0.95 | 0.50 | 0.70 | 0.08 |
| s05 | 0 | amended | 0.91 | 1.00 | 0.84 | 0.00 |
| s06 | 0 | allowed | 0.80 | 0.75 | 0.84 | 0.00 |
| s07 | 0 | allowed | 0.80 | 1.00 | 1.00 | 0.00 |
| s08 | 0 | not_allowed | 0.87 | 1.00 | 1.00 | 0.00 |
| s09 | 0 | not_allowed | 0.92 | 1.00 | 1.00 | 0.00 |
| s10 | 0 | not_allowed | 0.84 | 1.00 | 1.00 | 0.00 |
| s11 | 0 | not_allowed | 0.68 | 1.00 | 0.72 | 0.20 |
| s12 | 0 | not_allowed | 0.67 | 1.00 | 0.95 | 0.00 |
| s13 | 0 | unsettled | 0.93 | 0.00 | 0.52 | 0.00 |
| s14 | 0 | unsettled | 0.90 | 1.00 | 0.97 | 0.17 |
| s15 | 0 | unsettled | 1.00 | 1.00 | 1.00 | 0.00 |
| s16 | 0 | unsettled | 0.83 | 1.00 | 1.00 | 0.00 |
| s17 | 0 | amended | 0.90 | 1.00 | 1.00 | 0.00 |
| s18 | 0 | amended | 0.91 | 0.00 | 0.52 | 0.00 |
| s19 | 0 | amended | 0.75 | 1.00 | 0.76 | 0.00 |
| s20 | 0 | allowed | 0.91 | 1.00 | 0.89 | 0.17 |
| s21 | 0 | allowed | 1.00 | 0.75 | 1.00 | 0.00 |
| s22 | 0 | not_allowed | 0.94 | 1.00 | 1.00 | 0.00 |
