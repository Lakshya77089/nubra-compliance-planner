# Eval report

22 scenarios x 3 run(s) = 66 answers, errors 24. Values are means; [brackets] are 95% bootstrap intervals over scenarios.

- **quality** 0.695 [0.655, 0.733]  (per-run means: 0.878, 0.847, 0.360)
- **accuracy** 0.624 [0.574, 0.671]
- **key-point recall** 0.521 [0.441, 0.591] (keyword-only: 0.920; judge vs keyword agreement: 0.896)
- **citation recall** 0.924 [0.851, 0.977]
- **hallucination rate** 0.036 [0.016, 0.055], citation precision 0.969, citation support (judge) 0.973
- **context recall** 0.923: missed key points were 2 retrieval misses and 16 drafting misses
- cost/answer $0.00380, judge cost $0.06403, p50 24916 ms, p95 51058 ms
- judged by: {'gemini-flash-lite': 41, 'none (judge failed, keyword scoring)': 1}

| id | category | quality | accuracy | key points | citations | context recall | halluc. | cost $ | latency ms | missed (retrieval / drafting) |
|---|---|---|---|---|---|---|---|---|---|---|
| s01 | allowed | 0.64 | 0.56 | 0.40 | 0.93 | 1.00 | 0.04 | 0.00397 | 24249 | auth (d), principal (d×2), tech_savvy (d) errors: 1 |
| s02 | allowed | 0.79 | 0.73 | 0.67 | 1.00 | 1.00 | 0.00 | 0.00591 | 35920 |  errors: 1 |
| s03 | not_allowed | 0.66 | 0.58 | 0.44 | 0.89 | 1.00 | 0.00 | 0.00410 | 29242 | own_trades (d×2) errors: 1 |
| s04 | amended | 0.59 | 0.50 | 0.33 | 0.83 | 0.88 | 0.08 | 0.00399 | 30100 | networth (d), networth (r), vapt (d×2) errors: 1 |
| s05 | amended | 0.67 | 0.60 | 0.67 | 0.33 | 0.00 | 0.05 | 0.00459 | 49350 |  errors: 1 |
| s06 | allowed | 0.71 | 0.64 | 0.56 | 0.89 | 1.00 | 0.05 | 0.00423 | 28314 | broker_server (d) errors: 1 |
| s07 | allowed | 0.78 | 0.73 | 0.67 | 1.00 | 1.00 | 0.05 | 0.00358 | 39265 |  errors: 1 |
| s08 | not_allowed | 0.79 | 0.73 | 0.67 | 1.00 | 1.00 | 0.00 | 0.00374 | 24220 |  errors: 1 |
| s09 | not_allowed | 0.79 | 0.73 | 0.67 | 1.00 | 1.00 | 0.00 | 0.00341 | 18810 |  errors: 1 |
| s10 | not_allowed | 0.79 | 0.73 | 0.67 | 1.00 | 1.00 | 0.00 | 0.00342 | 20690 |  errors: 1 |
| s11 | not_allowed | 0.60 | 0.53 | 0.33 | 1.00 | 1.00 | 0.18 | 0.00342 | 22872 | exempt (d×2) errors: 1 |
| s12 | not_allowed | 0.70 | 0.62 | 0.56 | 0.78 | 0.67 | 0.00 | 0.00341 | 18803 | no_exec (r) errors: 1 |
| s13 | unsettled | 0.63 | 0.53 | 0.33 | 1.00 | 1.00 | 0.00 | 0.00292 | 24290 | conflict (d) errors: 1 |
| s14 | unsettled | 0.78 | 0.73 | 0.67 | 1.00 | nan | 0.08 | 0.00398 | 26410 |  errors: 1 |
| s15 | unsettled | 0.79 | 0.73 | 0.67 | 1.00 | 1.00 | 0.00 | 0.00398 | 26608 |  errors: 1 |
| s16 | unsettled | 0.78 | 0.73 | 0.67 | 1.00 | nan | 0.08 | 0.00258 | 16356 |  errors: 1 |
| s17 | amended | 0.79 | 0.73 | 0.67 | 1.00 | 1.00 | 0.00 | 0.00257 | 39034 |  errors: 1 |
| s18 | amended | 0.46 | 0.33 | 0.00 | 1.00 | 1.00 | 0.05 | 0.00408 | 28542 | doc11 (d×2) errors: 1 |
| s19 | amended | 0.71 | 0.63 | 0.50 | 1.00 | 1.00 | 0.00 | 0.00398 | 25259 | apr2026 (d) errors: 1 |
| s20 | allowed | 0.72 | 0.67 | 0.67 | 0.67 | 1.00 | 0.08 | 0.00382 | 25201 |  errors: 1 |
| s21 | allowed | 0.57 | 0.47 | 0.33 | 1.00 | 1.00 | 0.00 | 0.00435 | 27121 |  errors: 2 |
| s22 | not_allowed | 0.57 | 0.47 | 0.33 | 1.00 | 1.00 | 0.00 | 0.00391 | 34087 |  errors: 2 |
