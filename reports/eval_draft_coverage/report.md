# Eval report

22 scenarios x 3 run(s) = 66 answers, errors 0. Values are means; [brackets] are 95% bootstrap intervals over scenarios.

- **quality** 0.880 [0.817, 0.936]  (per-run means: 0.861, 0.897, 0.883)
- **accuracy** 0.859 [0.778, 0.929]
- **key-point recall** 0.805 [0.677, 0.916] (keyword-only: 0.907; judge vs keyword agreement: 0.898)
- **citation recall** 0.896 [0.783, 0.980]
- **hallucination rate** 0.035 [0.008, 0.079], citation precision 0.958, citation support (judge) 0.964
- **context recall** 0.917: missed key points were 5 retrieval misses and 23 drafting misses
- cost/answer $0.00439, judge cost $0.11620, p50 32255 ms, p95 60777 ms
- judged by: {'gemini-flash-lite': 62, 'groq-gpt-oss-20b': 4}

| id | category | quality | accuracy | key points | citations | context recall | halluc. | cost $ | latency ms | missed (retrieval / drafting) |
|---|---|---|---|---|---|---|---|---|---|---|
| s01 | allowed | 0.87 | 0.84 | 0.73 | 1.00 | 1.00 | 0.02 | 0.00440 | 36469 | principal (d×2), tech_savvy (d), tops (d) |
| s02 | allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.02 | 0.00601 | 48020 |  |
| s03 | not_allowed | 0.84 | 0.80 | 0.67 | 1.00 | 1.00 | 0.00 | 0.00488 | 45452 | own_trades (d×3) |
| s04 | amended | 0.59 | 0.50 | 0.33 | 0.50 | 0.67 | 0.07 | 0.00368 | 31033 | iso (r×2), networth (d×3), vapt (d), vapt (r×2) |
| s05 | amended | 0.84 | 0.80 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00514 | 41863 |  |
| s06 | allowed | 0.82 | 0.78 | 0.67 | 0.89 | 0.89 | 0.00 | 0.00443 | 37808 | broker_server (d), broker_server (r), whitebox (d) |
| s07 | allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00599 | 144031 |  |
| s08 | not_allowed | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 0.04 | 0.00403 | 36589 |  |
| s09 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00400 | 28845 |  |
| s10 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.02 | 0.00514 | 32297 |  |
| s11 | not_allowed | 0.76 | 0.70 | 0.50 | 1.00 | 1.00 | 0.00 | 0.00356 | 26941 | exempt (d×3) |
| s12 | not_allowed | 0.89 | 0.87 | 0.89 | 0.67 | 0.78 | 0.00 | 0.00347 | 26361 | alt (d) |
| s13 | unsettled | 0.52 | 0.40 | 0.00 | 1.00 | 1.00 | 0.00 | 0.00260 | 28409 | conflict (d×3) |
| s14 | unsettled | 0.82 | 0.80 | 0.67 | 1.00 | nan | 0.10 | 0.00627 | 48418 | not_covered (u) |
| s15 | unsettled | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.02 | 0.00443 | 31629 |  |
| s16 | unsettled | 0.91 | 1.00 | 1.00 | 1.00 | nan | 0.44 | 0.00333 | 24238 |  |
| s17 | amended | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00309 | 26384 |  |
| s18 | amended | 0.68 | 0.60 | 0.33 | 1.00 | 1.00 | 0.00 | 0.00436 | 43267 | doc11 (d×2) |
| s19 | amended | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00494 | 35907 |  |
| s20 | allowed | 0.95 | 0.93 | 1.00 | 0.67 | 1.00 | 0.00 | 0.00432 | 29798 |  |
| s21 | allowed | 0.95 | 0.95 | 0.92 | 1.00 | 1.00 | 0.04 | 0.00459 | 35423 | audit_trail (d) |
| s22 | not_allowed | 0.95 | 0.93 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00404 | 33228 |  |
