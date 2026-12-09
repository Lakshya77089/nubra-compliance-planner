# Eval report

22 scenarios x 3 run(s) = 64 answers, errors 0. Values are means; [brackets] are 95% bootstrap intervals over scenarios.
Merged from: reports/eval_final_r3, reports/eval_final_r3_rerun. Excluded 24 answers that failed because the evaluating machine lost its network connection (DNS / connection errors on every provider); other errors count as failures.

- **quality** 0.885 [0.830, 0.935]  (per-run means: 0.878, 0.896, 0.882)
- **accuracy** 0.865 [0.798, 0.927]
- **key-point recall** 0.807 [0.694, 0.908] (keyword-only: 0.902; judge vs keyword agreement: 0.872)
- **citation recall** 0.903 [0.828, 0.972]
- **hallucination rate** 0.035 [0.017, 0.054], citation precision 0.967, citation support (judge) 0.971
- **context recall** 0.950: missed key points were 2 retrieval misses and 27 drafting misses
- cost/answer $0.00376, judge cost $0.09899, p50 26965 ms, p95 45663 ms
- judged by: {'gemini-flash-lite': 63, 'none (judge failed, keyword scoring)': 1}

| id | category | quality | accuracy | key points | citations | context recall | halluc. | cost $ | latency ms | missed (retrieval / drafting) |
|---|---|---|---|---|---|---|---|---|---|---|
| s01 | allowed | 0.82 | 0.79 | 0.67 | 0.93 | 1.00 | 0.03 | 0.00393 | 26288 | auth (d×2), principal (d×2), tech_savvy (d) |
| s02 | allowed | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 0.03 | 0.00531 | 36856 |  |
| s03 | not_allowed | 0.80 | 0.76 | 0.67 | 0.78 | 1.00 | 0.00 | 0.00400 | 27962 | own_trades (d×3) |
| s04 | amended | 0.68 | 0.62 | 0.42 | 0.83 | 0.92 | 0.06 | 0.00394 | 30523 | experience (d), networth (d×2), networth (r), vapt (d×3) |
| s05 | amended | 0.89 | 0.87 | 1.00 | 0.33 | 0.33 | 0.03 | 0.00448 | 43443 |  |
| s06 | allowed | 0.87 | 0.84 | 0.78 | 0.89 | 1.00 | 0.03 | 0.00412 | 30143 | broker_server (d×2) |
| s07 | allowed | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 0.03 | 0.00382 | 35724 |  |
| s08 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00378 | 28578 |  |
| s09 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00345 | 22473 |  |
| s10 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00352 | 22981 |  |
| s11 | not_allowed | 0.73 | 0.70 | 0.50 | 1.00 | 1.00 | 0.15 | 0.00337 | 22700 | exempt (d×3) |
| s12 | not_allowed | 0.83 | 0.80 | 0.78 | 0.67 | 0.78 | 0.05 | 0.00322 | 20708 | alt (d), no_exec (r) |
| s13 | unsettled | 0.84 | 0.80 | 0.67 | 1.00 | 1.00 | 0.00 | 0.00302 | 22954 | conflict (d) |
| s14 | unsettled | 0.99 | 1.00 | 1.00 | 1.00 | nan | 0.06 | 0.00394 | 28966 |  |
| s15 | unsettled | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00395 | 26506 |  |
| s16 | unsettled | 0.97 | 1.00 | 1.00 | 1.00 | nan | 0.17 | 0.00240 | 15684 |  |
| s17 | amended | 0.84 | 0.80 | 0.67 | 1.00 | 1.00 | 0.00 | 0.00261 | 32319 | institutional (d) |
| s18 | amended | 0.51 | 0.40 | 0.00 | 1.00 | 1.00 | 0.06 | 0.00399 | 27811 | doc11 (d×3) |
| s19 | amended | 0.92 | 0.90 | 0.83 | 1.00 | 1.00 | 0.00 | 0.00419 | 28422 | apr2026 (d) |
| s20 | allowed | 0.91 | 0.90 | 1.00 | 0.50 | 1.00 | 0.06 | 0.00384 | 28992 |  |
| s21 | allowed | 0.94 | 0.92 | 0.88 | 1.00 | 1.00 | 0.00 | 0.00429 | 29666 | audit_trail (d) |
| s22 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00383 | 31712 |  |
