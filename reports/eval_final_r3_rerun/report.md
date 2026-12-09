# Eval report

22 scenarios x 1 run(s) = 22 answers, errors 0. Values are means; [brackets] are 95% bootstrap intervals over scenarios.

- **quality** 0.882 [0.814, 0.943]  (per-run means: 0.882)
- **accuracy** 0.861 [0.778, 0.936]
- **key-point recall** 0.786 [0.646, 0.911] (keyword-only: 0.867; judge vs keyword agreement: 0.828)
- **citation recall** 0.947 [0.886, 1.000]
- **hallucination rate** 0.034 [0.008, 0.070], citation precision 0.963, citation support (judge) 0.966
- **context recall** 1.000: missed key points were 0 retrieval misses and 11 drafting misses
- cost/answer $0.00369, judge cost $0.03496, p50 29338 ms, p95 37295 ms
- judged by: {'gemini-flash-lite': 22}

| id | category | quality | accuracy | key points | citations | context recall | halluc. | cost $ | latency ms | missed (retrieval / drafting) |
|---|---|---|---|---|---|---|---|---|---|---|
| s01 | allowed | 0.90 | 0.88 | 0.80 | 1.00 | 1.00 | 0.00 | 0.00385 | 30367 | auth (d) |
| s02 | allowed | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 0.09 | 0.00410 | 38729 |  |
| s03 | not_allowed | 0.79 | 0.73 | 0.67 | 0.67 | 1.00 | 0.00 | 0.00381 | 25402 | own_trades (d) |
| s04 | amended | 0.64 | 0.55 | 0.25 | 1.00 | 1.00 | 0.00 | 0.00384 | 31371 | experience (d), networth (d), vapt (d) |
| s05 | amended | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00427 | 31630 |  |
| s06 | allowed | 0.84 | 0.80 | 0.67 | 1.00 | 1.00 | 0.00 | 0.00390 | 33801 | broker_server (d) |
| s07 | allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00429 | 28641 |  |
| s08 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00388 | 37295 |  |
| s09 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00352 | 29799 |  |
| s10 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00372 | 27561 |  |
| s11 | not_allowed | 0.74 | 0.70 | 0.50 | 1.00 | 1.00 | 0.09 | 0.00328 | 22356 | exempt (d) |
| s12 | not_allowed | 0.76 | 0.73 | 0.67 | 0.67 | 1.00 | 0.14 | 0.00283 | 24519 | alt (d) |
| s13 | unsettled | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00322 | 20280 |  |
| s14 | unsettled | 1.00 | 1.00 | 1.00 | 1.00 | nan | 0.00 | 0.00385 | 34079 |  |
| s15 | unsettled | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00388 | 26304 |  |
| s16 | unsettled | 0.93 | 1.00 | 1.00 | 1.00 | nan | 0.33 | 0.00205 | 14340 |  |
| s17 | amended | 0.52 | 0.40 | 0.00 | 1.00 | 1.00 | 0.00 | 0.00269 | 18888 | institutional (d) |
| s18 | amended | 0.50 | 0.40 | 0.00 | 1.00 | 1.00 | 0.10 | 0.00380 | 26351 | doc11 (d) |
| s19 | amended | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00462 | 34749 |  |
| s20 | allowed | 0.92 | 0.90 | 1.00 | 0.50 | 1.00 | 0.00 | 0.00388 | 36574 |  |
| s21 | allowed | 0.88 | 0.85 | 0.75 | 1.00 | 1.00 | 0.00 | 0.00423 | 32211 | audit_trail (d) |
| s22 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00374 | 29338 |  |
