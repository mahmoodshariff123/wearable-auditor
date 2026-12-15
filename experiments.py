"""
experiments.py - Stage 5: run the benchmark on many fresh batches.

For each difficulty level and seed it builds a new batch of exports
(plant_errors.py), runs every chosen detector on the SAME exports, scores
them (score.py) and saves everything to results/<tag>.json, which the
Streamlit demo replays.

Results are reported per batch (seed) and then as mean +/- standard
deviation across seeds, so one lucky batch can't decide the story.

Examples:
  python experiments.py --detectors rules --seeds 20 --tag rules_20_seeds        (free)
  python experiments.py --detectors rules claude claude_calc --seeds 1 --tag opus_run
      (prints the estimated cost and stops; add --yes to spend it; --workers sets how
       many Claude calls run at the same time, default 4)
  python experiments.py --summary      (rebuild results/summary.md from every saved run)
"""

import argparse
import datetime
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import claude_detector
import rule_checker
import score
from plant_errors import LEVELS, batch_dir, build_batch, load_files, write_batch

ROOT = Path(__file__).parent
RESULTS_DIR = ROOT / "results"
DETECTORS = ["rules", "claude", "claude_calc"]


def run_detector(name, text, client, model, effort):
    if name == "rules":
        return rule_checker.detect(text)
    return claude_detector.review(text, client, calculator_on=(name == "claude_calc"),
                                  model=model, effort=effort, log=lambda line: None)


def save(path, data):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def run(args):
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    paid = [d for d in args.detectors if d != "rules"]
    n_files = len(seeds) * len(args.levels) * args.files
    estimate = sum(claude_detector.estimate_cost(d, n_files, args.model) for d in paid)
    print(f"Plan: {len(args.levels)} level(s) x {len(seeds)} seed(s) x {args.files} files = {n_files} files; "
          f"detectors: {', '.join(args.detectors)}")
    client = None
    if paid:
        print(f"Claude model {args.model}, effort {args.effort}. Estimated cost: about ${estimate:.2f}")
        if not args.yes:
            print("Nothing was sent to the API. Add --yes to run it.")
            return
        client = claude_detector.make_client()

    tag = args.tag or datetime.datetime.now().strftime("run_%Y%m%d_%H%M")
    out = RESULTS_DIR / f"{tag}.json"
    data = {"meta": {"tag": tag, "date": datetime.date.today().isoformat(), "levels": args.levels,
                     "seeds": seeds, "files_per_batch": args.files, "detectors": args.detectors,
                     "model": args.model if paid else None, "effort": args.effort if paid else None,
                     "stopped_early": None},
            "records": [], "files": {}, "keys": {}}
    jobs = []
    for level in args.levels:
        for seed in seeds:
            folder = batch_dir(level, seed)
            write_batch(build_batch(seed, level, args.files), folder)
            key = score.load_key(folder)                       # read by scoring only
            data["keys"][f"{level}/{seed}"] = key
            for name, text in load_files(folder).items():      # detectors get the text, nothing else
                data["files"][f"{level}/{seed}/{name}"] = text
                jobs += [(level, seed, name, det, text, key["files"][name]) for det in args.detectors]

    def add(job, result):
        level, seed, name, det, text, key_entry = job
        record = {"level": level, "seed": seed, "file": name, "detector": det, "result": result,
                  "score": score.score_file(result["findings"], key_entry, text)}
        data["records"].append(record)
        return record

    for job in jobs:                                           # the free detector, in order
        if job[3] == "rules":
            add(job, rule_checker.detect(job[4]))

    # Paid calls run a few at a time. Results are scored and saved here, in the main thread only.
    stop = None
    with ThreadPoolExecutor(max_workers=max(1, getattr(args, "workers", 1))) as pool:
        futures = {pool.submit(run_detector, job[3], job[4], client, args.model, args.effort): job
                   for job in jobs if job[3] != "rules"}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except Exception as error:                         # API trouble: keep what we have
                if stop is None:
                    stop = f"{type(error).__name__}: {error}"
                    print(f"Stopping Claude runs: {stop}")
                    for other in futures:
                        other.cancel()                         # calls not started yet are dropped
                continue
            s = add(job, result)["score"]
            print(f"{job[0]} seed {job[1]} {job[2]} {job[3]:<11} caught {s['n_caught']}/{s['n_errors']}, "
                  f"{s['n_findings']} finding(s), ${result['cost_usd']:.4f}"
                  + (f"  [{result['error']}]" if result.get("error") else ""), flush=True)
            save(out, data)                                    # save after every paid call
    data["records"].sort(key=lambda r: (args.levels.index(r["level"]), r["seed"], r["file"],
                                        DETECTORS.index(r["detector"])))
    data["meta"]["stopped_early"] = stop
    save(out, data)
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"\nSaved {len(data['records'])} results to {shown}\n")
    print(format_tables(summarize(data["records"]), title=tag))
    write_summary()


# ---------------------------------------------------------------- summaries

def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else None)


def summarize(records):
    """One row per (level, detector): pooled measures, plus the spread across seeds."""
    rows = []
    for level in LEVELS:
        for det in DETECTORS:
            group = [r for r in records if r["level"] == level and r["detector"] == det]
            if not group:
                continue
            row = {"level": level, "detector": det, **score.aggregate(group)}
            seeds = sorted({r["seed"] for r in group})
            per_seed = [score.aggregate([r for r in group if r["seed"] == s]) for s in seeds]
            row["seeds"] = len(seeds)
            for m in ("recall", "precision", "lookalike_false_alarm_rate", "hallucinated_per_file"):
                row[m + "_mean"], row[m + "_sd"] = mean_sd([p[m] for p in per_seed])
            rows.append(row)
    return rows


def fmt(mean, sd, percent=True):
    if mean is None:
        return "n/a"
    if percent:
        return f"{mean * 100:.0f}%" + (f" ± {sd * 100:.0f}" if sd is not None else "")
    return f"{mean:.2f}" + (f" ± {sd:.2f}" if sd is not None else "")


def pct(x):
    return "n/a" if x is None else f"{x * 100:.0f}%"


def format_tables(rows, title=""):
    head = ("| Level | Detector | Files (seeds) | Recall | Precision | Type correct | Look-alike false alarms "
            "| Hallucinated per file | Clean files flagged | Misquoted values | Cost per file |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|")
    lines = [f"### {title}", "", head] if title else [head]
    for r in rows:
        lines.append(
            f"| {r['level']} | {r['detector']} | {r['files']} ({r['seeds']}) "
            f"| {fmt(r['recall_mean'], r['recall_sd'])} | {fmt(r['precision_mean'], r['precision_sd'])} "
            f"| {pct(r['type_accuracy'])} | {fmt(r['lookalike_false_alarm_rate_mean'], r['lookalike_false_alarm_rate_sd'])} "
            f"| {fmt(r['hallucinated_per_file_mean'], r['hallucinated_per_file_sd'], percent=False)} "
            f"| {pct(r['clean_file_alarm_rate'])} | {pct(r['misquote_rate'])} | ${r['cost_per_file']:.4f} |")
    types = score.ERROR_TYPES
    lines += ["", "Catch rate by error type (caught / planted):", "",
              "| Level | Detector | " + " | ".join(t.replace("_", " ") for t in types) + " |",
              "|---|---|" + "---|" * len(types)]
    for r in rows:
        cells = []
        for t in types:
            planted = r["planted_by_type"].get(t, 0)
            caught = round((r["recall_by_type"].get(t) or 0) * planted)
            cells.append(f"{caught}/{planted}" if planted else "-")
        lines.append(f"| {r['level']} | {r['detector']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_summary():
    """Rebuild results/summary.md and summary.json from every saved run."""
    runs = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        if path.name == "summary.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        runs.append({"file": path.name, "meta": data["meta"], "rows": summarize(data["records"])})
    md = ["# Results", "", "Mean ± standard deviation across seeds (batches). Generated by `python experiments.py`.", ""]
    for run_ in runs:
        m = run_["meta"]
        note = f"model {m['model']}, effort {m['effort']}" if m.get("model") else "rules only"
        md.append(format_tables(run_["rows"], title=f"{m['tag']} ({note}, {m['date']})"))
        if m.get("stopped_early"):
            md.append(f"Stopped early: {m['stopped_early']}\n")
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "summary.md").write_text("\n".join(md), encoding="utf-8")
    (RESULTS_DIR / "summary.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    return runs


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Run the Wearable Data Auditor benchmark.")
    parser.add_argument("--detectors", nargs="+", choices=DETECTORS, default=["rules"])
    parser.add_argument("--levels", nargs="+", choices=list(LEVELS), default=list(LEVELS))
    parser.add_argument("--seeds", type=int, default=5, help="how many fresh batches per level")
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--files", type=int, default=6, help="exports (users) per batch")
    parser.add_argument("--model", default=claude_detector.MODEL, choices=sorted(claude_detector.PRICES))
    parser.add_argument("--effort", default=claude_detector.EFFORT, choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--workers", type=int, default=4, help="paid Claude calls running at the same time")
    parser.add_argument("--tag", help="name of the results file")
    parser.add_argument("--yes", action="store_true", help="really call the Claude API (costs money)")
    parser.add_argument("--summary", action="store_true", help="only rebuild results/summary.md")
    args = parser.parse_args()
    if args.summary:
        runs = write_summary()
        print((RESULTS_DIR / "summary.md").read_text(encoding="utf-8") if runs else "No saved runs yet.")
        return
    run(args)


if __name__ == "__main__":
    main()
