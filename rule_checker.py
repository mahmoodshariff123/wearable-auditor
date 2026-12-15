"""
rule_checker.py - Detector (a): hand-written data-quality rules. No AI.

It reads only the export text and applies the same domain knowledge Claude is
given in its prompt, as fixed thresholds:

  implausible_reading    a sample outside 30-220 bpm, or more than 50 bpm above
                         both neighbouring samples while a main sleep session runs
  summary_mismatch       summary max/min differ from the samples, or avg by more than 1
  units_mixup            distance_meters / steps outside 0.3-1.4 m (days with 1,000+ steps)
  sleep_total_mismatch   stages vs asleep, asleep + awake vs in bed, in bed vs the
                         session's own window: any gap over 60 seconds
  timezone_shift         one day whose UTC offset differs from both neighbouring days,
                         which agree with each other (travel changes 2+ days)
  duplicate_record       two main (non-nap) sleep sessions that overlap in time

Terra re-sends Daily records with updated values; for the day-by-day timezone
check only the latest version of each day counts.

Run it with:   python rule_checker.py data/easy/seed_001
"""

import json
import statistics
import sys
from pathlib import Path

from terra_data import offset_minutes, parse_time

HR_RANGE = (30, 220)
SPIKE_BPM = 50
STRIDE_RANGE = (0.3, 1.4)
MIN_STEPS_FOR_STRIDE = 1000
TOLERANCE_SECONDS = 60
AVG_TOLERANCE = 1.0


def finding(refs, error_type, explanation, cited):
    return {"refs": refs, "error_type": error_type, "explanation": explanation,
            "values_cited": [{"ref": r, "field": f, "value": str(v)} for r, f, v in cited]}


def sleep_windows(sleeps):
    out = []
    for r in sleeps:
        meta = r["data"]["metadata"]
        if not meta.get("is_nap"):
            out.append((parse_time(meta["start_time"]), parse_time(meta["end_time"]), r["ref"]))
    return out


def check_daily(r, windows):
    found = []
    ref, data = r["ref"], r["data"]
    samples = data["heart_rate_data"]["detailed"]["hr_samples"]
    summary = data["heart_rate_data"]["summary"]
    field = "heart_rate_data.detailed.hr_samples[{}].bpm"

    odd = [(i, s["bpm"]) for i, s in enumerate(samples) if not HR_RANGE[0] <= s["bpm"] <= HR_RANGE[1]]
    for i in range(1, len(samples) - 1):
        moment = parse_time(samples[i]["timestamp"])
        asleep = any(start <= moment < end for start, end, _ in windows)
        jump = samples[i]["bpm"] - max(samples[i - 1]["bpm"], samples[i + 1]["bpm"])
        if asleep and jump > SPIKE_BPM and (i, samples[i]["bpm"]) not in odd:
            odd.append((i, samples[i]["bpm"]))
    if odd:
        found.append(finding([ref], "implausible_reading",
                             "Heart-rate reading(s) that can't be real: " +
                             ", ".join(f"{b} bpm at {samples[i]['timestamp']}" for i, b in odd) + ".",
                             [(ref, field.format(i), b) for i, b in odd]))

    bpms = [s["bpm"] for s in samples]
    wrong = []
    if summary.get("max_hr_bpm") is not None and summary["max_hr_bpm"] != max(bpms):
        wrong.append(("max_hr_bpm", summary["max_hr_bpm"], max(bpms)))
    if summary.get("min_hr_bpm") is not None and summary["min_hr_bpm"] != min(bpms):
        wrong.append(("min_hr_bpm", summary["min_hr_bpm"], min(bpms)))
    if summary.get("avg_hr_bpm") is not None and abs(summary["avg_hr_bpm"] - statistics.mean(bpms)) > AVG_TOLERANCE:
        wrong.append(("avg_hr_bpm", summary["avg_hr_bpm"], round(statistics.mean(bpms), 1)))
    if wrong:
        found.append(finding([ref], "summary_mismatch",
                             "; ".join(f"{name} is {said} but the samples give {real}" for name, said, real in wrong) + ".",
                             [(ref, f"heart_rate_data.summary.{name}", said) for name, said, _ in wrong]))

    steps, meters = data["distance_data"].get("steps"), data["distance_data"].get("distance_meters")
    if steps and meters is not None and steps >= MIN_STEPS_FOR_STRIDE:
        stride = meters / steps
        if not STRIDE_RANGE[0] <= stride <= STRIDE_RANGE[1]:
            found.append(finding([ref], "units_mixup",
                                 f"{meters} 'meters' over {steps} steps is a stride of {stride:.4f} m: "
                                 f"the distance is not in meters.",
                                 [(ref, "distance_data.distance_meters", meters), (ref, "distance_data.steps", steps)]))
    return found


def check_sleep(r):
    ref, data = r["ref"], r["data"]
    meta, d = data["metadata"], data["sleep_durations_data"]
    asleep, awake, in_bed = (d["asleep"]["duration_asleep_state_seconds"],
                             d["awake"]["duration_awake_state_seconds"], d["other"]["duration_in_bed_seconds"])
    stages = (d["asleep"]["duration_deep_sleep_state_seconds"] + d["asleep"]["duration_light_sleep_state_seconds"]
              + d["asleep"]["duration_REM_sleep_state_seconds"])
    window = (parse_time(meta["end_time"]) - parse_time(meta["start_time"])).total_seconds()
    problems, cited = [], []
    if abs(stages - asleep) > TOLERANCE_SECONDS:
        problems.append(f"deep + light + REM = {stages} s but asleep = {asleep} s")
        cited.append((ref, "sleep_durations_data.asleep.duration_asleep_state_seconds", asleep))
    if abs(asleep + awake - in_bed) > TOLERANCE_SECONDS:
        problems.append(f"asleep + awake = {asleep + awake} s but in bed = {in_bed} s")
        cited.append((ref, "sleep_durations_data.other.duration_in_bed_seconds", in_bed))
    if abs(in_bed - window) > TOLERANCE_SECONDS:
        problems.append(f"in bed = {in_bed} s but end_time - start_time = {window:.0f} s")
        cited += [(ref, "metadata.start_time", meta["start_time"]), (ref, "metadata.end_time", meta["end_time"])]
    if not problems:
        return []
    return [finding([ref], "sleep_total_mismatch", "; ".join(problems) + ".", cited)]


def check_duplicates(windows):
    found = []
    for i, (s1, e1, r1) in enumerate(windows):
        for s2, e2, r2 in windows[i + 1:]:
            if s1 < e2 and s2 < e1:
                found.append(finding([r1, r2], "duplicate_record",
                                     f"Main sleep sessions {r1} and {r2} overlap in time: the same night twice.",
                                     [(r1, "metadata.start_time", s1.isoformat()), (r2, "metadata.start_time", s2.isoformat())]))
    return found


def check_timezones(dailies):
    latest = {}
    for r in dailies:                                   # later arrivals replace earlier versions of a day
        meta = r["data"]["metadata"]
        latest[(meta["start_time"], meta["end_time"])] = r
    days = sorted(latest.values(), key=lambda r: r["data"]["metadata"]["start_time"][:10])
    offsets = [offset_minutes(r["data"]["metadata"]["start_time"]) for r in days]
    found = []
    for k in range(1, len(days) - 1):
        if offsets[k] != offsets[k - 1] and offsets[k] != offsets[k + 1] and offsets[k - 1] == offsets[k + 1]:
            ref, start = days[k]["ref"], days[k]["data"]["metadata"]["start_time"]
            found.append(finding([ref], "timezone_shift",
                                 f"{ref} is stamped {start[-6:]} while the days on both sides use "
                                 f"{days[k - 1]['data']['metadata']['start_time'][-6:]}.",
                                 [(ref, "metadata.start_time", start)]))
    return found


def detect(text):
    """Run every rule on one export. Same result shape as the Claude detector, at no cost."""
    export = json.loads(text)
    dailies = [r for r in export["records"] if r["type"] == "daily"]
    sleeps = [r for r in export["records"] if r["type"] == "sleep"]
    windows = sleep_windows(sleeps)
    findings = []
    for r in dailies:
        findings += check_daily(r, windows)
    for r in sleeps:
        findings += check_sleep(r)
    findings += check_duplicates(windows)
    findings += check_timezones(dailies)
    return {"findings": findings, "error": None, "steps": [], "turns": 0, "cost_usd": 0.0}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from plant_errors import load_files
    if len(sys.argv) != 2:
        print("Usage: python rule_checker.py data/easy/seed_001")
        return
    folder = Path(sys.argv[1])
    results = {}
    for name, text in load_files(folder).items():
        results[name] = detect(text)
        print(f"{name}: {len(results[name]['findings'])} finding(s)")
        for f in results[name]["findings"]:
            print(f"   {f['error_type']} {', '.join(f['refs'])}: {f['explanation']}")
    (folder / "findings_rules.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved. Score it: python score.py {folder} rules")


if __name__ == "__main__":
    main()
