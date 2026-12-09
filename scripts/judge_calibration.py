"""Calibrate the eval judge against a human, so its key-point verdicts can be trusted.

1. Make a labelling sheet from an eval run (blind: it does not show the judge's or the
   keyword scorer's verdict):

       python scripts/judge_calibration.py sample reports/eval_x --n 30

   writes reports/judge_calibration/to_label.csv. Disagreements between judge and keyword
   scoring are sampled first (they are where calibration matters), then random items.

2. Fill the `human` column with yes / no: does the answer cover the key point (same
   meaning; wording may differ)?

3. Score it:

       python scripts/judge_calibration.py score

   prints how often the judge and the keyword scorer agree with you, and Cohen's kappa
   (agreement corrected for chance; > 0.6 is usually read as substantial).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from planner.evaluation.scorer import answer_text  # noqa: E402

OUT = ROOT / "reports" / "judge_calibration"


def kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    if not n:
        return 0.0
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def sample(run_dir: str, n: int, seed: int = 0) -> Path:
    scen = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "eval" / "scenarios.jsonl", encoding="utf-8")}
    items = []
    for line in open(Path(run_dir) / "results.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if "score" not in r:
            continue
        kp_text = {k["id"]: k["text"] for k in scen[r["id"]]["key_points"]}
        for v in r["score"]["kp_verdicts"]:
            if v["judge"] is None:
                continue
            items.append({"scenario": r["id"], "run": r.get("run", 0), "kp": v["id"], "key_point": kp_text[v["id"]],
                          "answer": answer_text(r["response"])[:3000], "judge": v["judge"], "keyword": v["keyword"]})
    if not items:
        raise SystemExit("no judged key points in this run (was a judge model configured?)")
    rng = random.Random(seed)
    disagree = [i for i in items if i["judge"] != i["keyword"]]
    agree = [i for i in items if i["judge"] == i["keyword"]]
    rng.shuffle(disagree)
    rng.shuffle(agree)
    picked = (disagree[: n // 2] + agree)[:n] if len(disagree) >= n // 2 else (disagree + agree)[:n]
    rng.shuffle(picked)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "to_label.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "scenario", "key_point", "answer", "human"])
        for i, it in enumerate(picked):
            w.writerow([i, it["scenario"], it["key_point"], it["answer"], ""])
    (OUT / "verdicts.json").write_text(json.dumps(
        [{"item": i, "judge": it["judge"], "keyword": it["keyword"], "scenario": it["scenario"], "kp": it["kp"]}
         for i, it in enumerate(picked)], indent=1))
    return OUT / "to_label.csv"


def score() -> dict:
    labels = {}
    with open(OUT / "to_label.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            h = row["human"].strip().lower()
            if h in ("yes", "y", "1", "true"):
                labels[int(row["item"])] = True
            elif h in ("no", "n", "0", "false"):
                labels[int(row["item"])] = False
    v = {x["item"]: x for x in json.loads((OUT / "verdicts.json").read_text())}
    ids = sorted(i for i in labels if i in v)
    human = [labels[i] for i in ids]
    judge = [v[i]["judge"] for i in ids]
    keyword = [v[i]["keyword"] for i in ids]
    res = {"labelled": len(ids),
           "judge_agreement": sum(a == b for a, b in zip(judge, human)) / len(ids) if ids else 0.0,
           "keyword_agreement": sum(a == b for a, b in zip(keyword, human)) / len(ids) if ids else 0.0,
           "judge_kappa": kappa(judge, human), "keyword_kappa": kappa(keyword, human)}
    (OUT / "calibration.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("run_dir")
    s.add_argument("--n", type=int, default=30)
    sub.add_parser("score")
    a = ap.parse_args()
    if a.cmd == "sample":
        print(f"label the 'human' column (yes/no) in {sample(a.run_dir, a.n)}, then run: "
              f"python scripts/judge_calibration.py score")
    else:
        print(json.dumps(score(), indent=2))


if __name__ == "__main__":
    main()
