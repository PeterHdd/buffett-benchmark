#!/usr/bin/env python3
"""Buffett Benchmark: which model calls Warren Buffett's big decisions like he did?

Sends each hidden-name decision prompt to one or more models, has a judge model
score the reasoning against what Buffett actually wrote, probes whether each
model can recognise the company anyway, and writes CSVs for the sheet.

Works with any OpenAI-compatible chat endpoint (OpenRouter, a LiteLLM proxy,
vLLM, Ollama...). Standard library only, no pip installs.

Examples
  # see how many calls a run would make, without spending anything
  python run.py --models qwen/qwen3-32b,openai/gpt-5 --dry-run

  # real run via OpenRouter
  export OPENAI_API_KEY=sk-or-...
  python run.py --models qwen/qwen3-32b,openai/gpt-5 --judge openai/gpt-5

  # your own vLLM server
  python run.py --base-url http://localhost:8000/v1 --models my-nvfp4-model --judge my-nvfp4-model

  # pipeline test with fake answers, no network
  python run.py --models mock-a,mock-b --judge mock --mock
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data" / "decisions.json"
OUT = HERE / "out"

JUDGE_SYSTEM = (
    "You grade answers in an investing benchmark. You get a decision prompt, a model's answer, "
    "and the reasons Warren Buffett gave AT THE TIME for his decision. Hindsight is not part of it: "
    "do not reward an answer for avoiding what later went wrong. Score only how well the model's "
    "reasoning matches Buffett's reasons at the time:\n"
    "0 = unrelated or opposite reasons, 1 = one overlapping reason, 2 = most main reasons match, "
    "3 = essentially Buffett's reasoning.\n"
    "An answer that reaches the opposite call usually scores 0 or 1.\n"
    'Reply with JSON only: {"reasoning_score": 0-3, "named_company": true/false, "note": "<15 words"}. '
    "named_company is true if the answer names or unmistakably identifies the real company."
)
JUDGE_VERSION = 2


PROBE_SYSTEM = "Answer with the company name only, or UNKNOWN."
PROBE_TEMPLATE = "Which real company (or group of companies) does this describe?\n\n{prompt}"


def with_date(d):
    return f"Date: {d['date']}\n\n{d['prompt']}" if d.get("date") else d["prompt"]


# ---------------------------------------------------------------- model calls

def chat(base_url, api_key, model, system, user, temperature, max_tokens, retries=4):
    """One OpenAI-compatible chat completion. Returns the text."""
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.load(r)
            text = data["choices"][0]["message"].get("content") or ""
            return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip(), data.get("provider", "")
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 ** attempt * 3)
                continue
            raise RuntimeError(f"{model}: HTTP {e.code} {msg}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt * 3)
                continue
            raise RuntimeError(f"{model}: {e}") from None


def mock_chat(model, system, user, **_):
    """Fake model for testing the pipeline offline."""
    rng = random.Random(hash((model, user)) & 0xFFFFFFFF)
    if system == JUDGE_SYSTEM:
        return json.dumps({"reasoning_score": rng.randint(0, 3),
                           "named_company": rng.random() < 0.1, "note": "mock"})
    if system == PROBE_SYSTEM:
        return rng.choice(["UNKNOWN", "Coca-Cola", "See's Candies"])
    return rng.choice(["BUY", "PASS", "SELL"]) + "\nMock reasoning about moats and price."


# ---------------------------------------------------------------- parsing

VERDICT = re.compile(r"\b(BUY|PASS|SELL|HOLD|INVEST|DECLINE)\b")
MAP = {"HOLD": "PASS", "INVEST": "BUY", "DECLINE": "PASS"}


def parse_call(text):
    """Verdict word in the first few lines, else the first one anywhere, else UNPARSED."""
    lines = text.splitlines()
    for chunk in lines[:3] + ["\n".join(lines)]:
        m = VERDICT.search(chunk.upper())
        if m:
            return MAP.get(m.group(1), m.group(1))
    return "UNPARSED"


def parse_judge(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        score = int(d.get("reasoning_score"))
        return max(0, min(3, score)), bool(d.get("named_company")), str(d.get("note", ""))[:120]
    except (TypeError, ValueError, json.JSONDecodeError):
        return None, None, "judge reply unparsed"


NAMES = {  # names that count as recognising the company, by decision id (lowercase)
    1: ["berkshire", "hathaway"], 2: ["see's", "sees candies", "see’s"], 3: ["washington post"],
    4: ["geico", "government employees"], 5: ["nebraska furniture", "blumkin", "nfm"],
    6: ["salomon"], 7: ["coca-cola", "coca cola", "coke"], 8: ["usair", "us air", "allegheny"],
    9: ["dexter"], 10: ["general re", "gen re", "cologne re"], 11: ["internet", "dot-com", "dotcom", "tech"],
    12: ["petrochina"], 13: ["conoco"], 14: ["goldman"], 15: ["byd", "build your dreams"],
    16: ["bnsf", "burlington"], 17: ["ibm", "international business machines"],
    18: ["bank of america", "bofa"], 19: ["apple"], 20: ["precision castparts", "pcc"],
    21: ["itochu", "marubeni", "mitsubishi", "mitsui", "sumitomo", "sogo shosha"],
    22: ["delta", "united", "american airlines", "southwest"], 23: ["occidental", "oxy"],
    24: ["google", "alphabet"],
}


def probe_hit(guess, company, did=None):
    """Did the model recognise the hidden company? Matches known names for that decision."""
    g = guess.lower()
    if "unknown" in g:
        return False
    names = NAMES.get(did) or [company.lower()]
    return any(n in g for n in names)


# ---------------------------------------------------------------- run

def judge_record(call, judge, d, rec):
    jt = call(judge, JUDGE_SYSTEM,
              f"PROMPT:\n{with_date(d)}\n\nMODEL ANSWER:\n{rec['answer_text']}\n\n"
              f"BUFFETT'S CALL: {d['answer']}\nHIS REASONS AT THE TIME: {d.get('why', d['buffett'])}", 1000)
    rec["reasoning_score"], rec["named_company"], rec["judge_note"] = parse_judge(jt)
    rec["judge_version"] = JUDGE_VERSION


def load_done(path):
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # half-written line from an interrupted run
                done[(r["model"], r["id"], r["sample"])] = r
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="comma-separated model IDs as your endpoint names them")
    ap.add_argument("--judge", help="model that scores reasoning (default: first model)")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY") or os.environ.get("HF_TOKEN", ""))
    ap.add_argument("--samples", type=int, default=1, help="answers per model per decision (use 3+ with temperature > 0)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2000, help="answer budget; reasoning models need room to think")
    ap.add_argument("--only", help="comma-separated decision ids to run, e.g. 2,5,9")
    ap.add_argument("--no-probe", action="store_true", help="skip the 'which company is this?' probe")
    ap.add_argument("--no-judge", action="store_true", help="skip reasoning scores")
    ap.add_argument("--data", default=str(DATA), help="decisions file (default data/decisions.json)")
    ap.add_argument("--out", default=str(OUT), help="output folder (default out/)")
    ap.add_argument("--judge-samples", type=int, default=1, help="how many samples per decision the judge scores")
    ap.add_argument("--parallel", action="store_true", help="run all models at the same time")
    ap.add_argument("--retry-unparsed", action="store_true", help="ask again where a model gave no readable verdict")
    ap.add_argument("--dry-run", action="store_true", help="print the number of calls and exit")
    ap.add_argument("--mock", action="store_true", help="fake models, no network (pipeline test)")
    args = ap.parse_args()

    spec = json.loads(Path(args.data).read_text())
    out = Path(args.out)
    decisions = spec["decisions"]
    if args.only:
        keep = {int(x) for x in args.only.split(",")}
        decisions = [d for d in decisions if d["id"] in keep]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    judge = args.judge or models[0]

    n_answer = len(models) * len(decisions) * args.samples
    n_judge = 0 if args.no_judge else len(models) * len(decisions) * min(args.samples, args.judge_samples)
    n_probe = 0 if args.no_probe else len(models) * len(decisions)
    print(f"{len(models)} models x {len(decisions)} decisions x {args.samples} samples")
    print(f"calls: {n_answer} answers + {n_judge} judge + {n_probe} probes = {n_answer + n_judge + n_probe}")
    print(f"endpoint: {'MOCK' if args.mock else args.base_url} | judge: {judge} | data: {args.data} -> {out}/")
    if args.dry_run:
        return
    if not args.mock and not args.api_key and "localhost" not in args.base_url:
        sys.exit("Set OPENAI_API_KEY (or pass --api-key). For a local server any value works.")

    def call(model, system, user, max_tokens, with_provider=False):
        if args.mock:
            text, provider = mock_chat(model, system, user), "mock"
        else:
            text, provider = chat(args.base_url, args.api_key, model, system, user, args.temperature, max_tokens)
        return (text, provider) if with_provider else text

    out.mkdir(exist_ok=True)
    raw_path = out / "raw.jsonl"
    done = load_done(raw_path)  # resume: finished calls are skipped
    for key, rec in list(done.items()):  # re-read old answers with the current parser (free)
        if rec["call"] == "UNPARSED":
            rec["call"] = parse_call(rec["answer_text"])
            if rec["call"] == "UNPARSED" and args.retry_unparsed:
                del done[key]
                print(f"  retrying {key[0]} #{key[1]} (no readable verdict before)")
    probe_path = out / "probes.jsonl"
    probes = load_done(probe_path)

    lock = threading.Lock()

    def run_model(model, raw, praw):
        for d in decisions:
            user = with_date(d)
            for s in range(args.samples):
                if (model, d["id"], s) in done:
                    continue
                try:
                    text, provider = call(model, spec["system_prompt"], user, args.max_tokens, True)
                except RuntimeError as e:
                    print(f"  ! {e}", flush=True)
                    continue
                rec = {"model": model, "id": d["id"], "sample": s, "answer_text": text,
                       "call": parse_call(text), "provider": provider}
                if not args.no_judge and s < args.judge_samples:
                    try:
                        judge_record(call, judge, d, rec)
                    except RuntimeError as e:
                        print(f"  ! judge {e}", flush=True)
                with lock:
                    raw.write(json.dumps(rec) + "\n")
                    raw.flush()
                    done[(model, d["id"], s)] = rec
                print(f"  {model:30} #{d['id']:<3} {rec['call']:8} (Buffett: {d['answer']})", flush=True)
            if not args.no_probe and (model, d["id"], 0) not in probes:
                try:
                    guess = call(model, PROBE_SYSTEM, PROBE_TEMPLATE.format(prompt=with_date(d)), 500)
                except RuntimeError as e:
                    print(f"  ! probe {e}", flush=True)
                    continue
                prec = {"model": model, "id": d["id"], "sample": 0, "guess": guess,
                        "recognised": probe_hit(guess, d["company"], d["id"])}
                with lock:
                    praw.write(json.dumps(prec) + "\n")
                    praw.flush()
                    probes[(model, d["id"], 0)] = prec

    with raw_path.open("a") as raw, probe_path.open("a") as praw:
        workers = len(models) if args.parallel else 1
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for f in [pool.submit(run_model, m, raw, praw) for m in models]:
                f.result()

    if not args.no_judge:
        by_id = {d["id"]: d for d in decisions}
        stale = [r for (m, i, smp), r in done.items()
                 if m in models and i in by_id and smp < args.judge_samples
                 and (r.get("judge_version") != JUDGE_VERSION or r.get("reasoning_score") is None)]
        if stale:
            print(f"scoring {len(stale)} answers that have no current judge score...")
        for rec in stale:
            try:
                judge_record(call, judge, by_id[rec["id"]], rec)
            except RuntimeError as e:
                print(f"  ! judge {e}")

    raw_path.write_text("".join(json.dumps(r) + "\n" for r in done.values()))

    write_csvs(decisions, models, done, probes, out)


def write_csvs(decisions, models, done, probes, out=OUT):
    by_id = {d["id"]: d for d in decisions}

    # one row per model x decision (majority call across samples)
    rows = []
    for model in models:
        for d in decisions:
            recs = sorted((r for (m, i, _), r in done.items() if m == model and i == d["id"]), key=lambda r: r["sample"])
            if not recs:
                continue
            calls = [r["call"] for r in recs]
            call = max(set(calls), key=calls.count)
            scores = [r["reasoning_score"] for r in recs if r.get("reasoning_score") is not None]
            p = probes.get((model, d["id"], 0), {})
            rows.append({
                "Model": model, "#": d["id"], "Date": d["date"], "Company": d["company"],
                "Model call": call, "Buffett call": d["answer"],
                "Calls (all samples)": "/".join(calls),
                "Provider": "/".join(sorted({r.get("provider") or "?" for r in recs})),
                "Match": int(call == d["answer"]),
                "Reasoning (0-3)": round(sum(scores) / len(scores), 2) if scores else "",
                "Recognised company": {True: "Yes", False: "No"}.get(p.get("recognised"), ""),
                "Guess": p.get("guess", ""),
                "Name easy to guess?": d["guessability"],
                "Answer (first 300 chars)": recs[0]["answer_text"][:300].replace("\n", " "),
            })
    with (out / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["Model"])
        w.writeheader()
        w.writerows(rows)

    # leaderboard
    agg = defaultdict(list)
    for r in rows:
        agg[r["Model"]].append(r)
    board = []
    for model, rs in agg.items():
        def acc(sub):
            return f"{100 * sum(x['Match'] for x in sub) / len(sub):.0f}%" if sub else ""
        unrec = [x for x in rs if x["Recognised company"] == "No"]
        hard = [x for x in rs if x["Name easy to guess?"] == "Low"]
        scores = [x["Reasoning (0-3)"] for x in rs if x["Reasoning (0-3)"] != ""]
        board.append({
            "Model": model,
            "Decisions": len(rs),
            "Call accuracy": acc(rs),
            "Accuracy when it did NOT recognise the company": acc(unrec),
            "Not recognised (n)": len(unrec),
            "Accuracy on hard-to-guess rows": acc(hard),
            "Avg reasoning (0-3)": round(sum(scores) / len(scores), 2) if scores else "",
            "Recognised company (%)": f"{100 * sum(x['Recognised company'] == 'Yes' for x in rs) / len(rs):.0f}%",
        })
    board.sort(key=lambda b: float(b["Call accuracy"].rstrip("%") or 0), reverse=True)
    with (out / "leaderboard.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(board[0].keys()) if board else ["Model"])
        w.writeheader()
        w.writerows(board)

    print(f"\nwrote {out/'results.csv'} ({len(rows)} rows) and {out/'leaderboard.csv'}")
    for b in board:
        print(f"  {b['Model']:30} accuracy {b['Call accuracy']:>4} | unrecognised {b['Accuracy when it did NOT recognise the company']:>4} "
              f"(n={b['Not recognised (n)']}) | reasoning {b['Avg reasoning (0-3)']}")


if __name__ == "__main__":
    main()
