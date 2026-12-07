#!/usr/bin/env python3
"""Compare the run with clues (results/named) against the blind run (results/blind).

Prints the per-model leaderboard for both runs, the per-decision comparison,
and every call that changed between the runs. Writes results/comparison.csv.

  python compare.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
DECISIONS = {d["id"]: d for d in json.loads((HERE / "data" / "decisions.json").read_text())["decisions"]}
MISTAKES = {1, 8, 9, 10, 13, 17, 20}  # deals Buffett later called mistakes


def load(run):
    folder = HERE / "results" / run
    answers = defaultdict(list)
    for line in (folder / "raw.jsonl").read_text().splitlines():
        r = json.loads(line)
        answers[(r["model"], r["id"])].append(r)
    probes = {}
    for line in (folder / "probes.jsonl").read_text().splitlines():
        p = json.loads(line)
        probes[(p["model"], p["id"])] = p
    out = {}
    for key, rs in answers.items():
        rs.sort(key=lambda r: r["sample"])
        calls = [r["call"] for r in rs]
        majority = max(set(calls), key=calls.count)
        scores = [r["reasoning_score"] for r in rs if r.get("reasoning_score") is not None]
        out[key] = {
            "call": majority,
            "calls": "/".join(calls),
            "match": int(majority == DECISIONS[key[1]]["answer"]),
            "score": scores[0] if scores else None,
            "recognised": bool(probes.get(key, {}).get("recognised")),
        }
    return out


def main():
    named, blind = load("named"), load("blind")
    models = sorted({m for m, _ in named})
    ids = sorted(DECISIONS)

    def pct(xs):
        return f"{100 * sum(xs) / len(xs):.0f}%" if xs else "-"

    def avg(xs):
        xs = [x for x in xs if x is not None]
        return f"{sum(xs) / len(xs):.2f}" if xs else "-"

    print(f"{'model':45} {'clues':>6} {'blind':>6} {'recog clues':>12} {'recog blind':>12} {'reason clues':>13} {'reason blind':>13}")
    for m in models:
        row = [pct([R[(m, i)]["match"] for i in ids]) for R in (named, blind)]
        row += [pct([R[(m, i)]["recognised"] for i in ids]) for R in (named, blind)]
        row += [avg([R[(m, i)]["score"] for i in ids]) for R in (named, blind)]
        print(f"{m:45} {row[0]:>6} {row[1]:>6} {row[2]:>12} {row[3]:>12} {row[4]:>13} {row[5]:>13}")

    n_total = sum(named[(m, i)]["match"] for m in models for i in ids)
    b_total = sum(blind[(m, i)]["match"] for m in models for i in ids)
    calls = len(models) * len(ids)
    print(f"\nall models: {n_total}/{calls} with clues, {b_total}/{calls} blind")
    for label, group in (("admitted mistakes", MISTAKES), ("other decisions", set(ids) - MISTAKES)):
        n = sum(named[(m, i)]["match"] for m in models for i in group)
        b = sum(blind[(m, i)]["match"] for m in models for i in group)
        print(f"{label:18} {n}/{len(models) * len(group)} with clues, {b} blind")

    rows = []
    print(f"\n{'#':>3} {'decision':30} {'Buffett':7} {'clues':>6} {'blind':>6}")
    for i in ids:
        d = DECISIONS[i]
        n = sum(named[(m, i)]["match"] for m in models)
        b = sum(blind[(m, i)]["match"] for m in models)
        print(f"{i:>3} {d['company'][:30]:30} {d['answer']:7} {n:>4}/{len(models)} {b:>4}/{len(models)}")
        rows.append({"id": i, "date": d["date"], "company": d["company"], "buffett": d["answer"],
                     "admitted_mistake": i in MISTAKES, "models_agreeing_with_clues": n,
                     "models_agreeing_blind": b, "models": len(models)})

    print("\ncalls that changed (with clues -> blind):")
    for m in models:
        for i in ids:
            if named[(m, i)]["call"] != blind[(m, i)]["call"]:
                print(f"  {m:45} #{i:<3} {DECISIONS[i]['company'][:28]:28} {named[(m, i)]['call']} -> {blind[(m, i)]['call']}")

    with (HERE / "results" / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nwrote results/comparison.csv")


if __name__ == "__main__":
    main()
