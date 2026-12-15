"""
plant_errors.py - Stage 2: hide known data-quality errors in the exports, and keep the key.

For one batch (a seed and a difficulty level) this file:

  1. invents several users, each with ten days of clean Terra data (terra_data.py);
  2. plants ERRORS in some of them, each a problem real wearable data has;
  3. plants innocent LOOK-ALIKES that seem wrong at first glance but are fine;
  4. shuffles the exports and numbers them U01, U02, ... so nobody can find the
     planted ones by position; records are numbered D-01.. / S-01.. in the order
     their webhooks arrived;
  5. writes the exports (what detectors read) and, separately, the answer key
     (only score.py reads it).

Errors:
  implausible_reading    a heart-rate reading no human produces (a sensor glitch)
  summary_mismatch       a Daily summary (avg/max/min HR) that disagrees with its samples
  units_mixup            distance in km or feet instead of meters
  sleep_total_mismatch   sleep stage or in-bed durations that don't add up
  timezone_shift         one day stamped with the wrong UTC offset (no travel)
  duplicate_record       the same night's sleep delivered twice under two summary_ids

Innocent look-alikes (NOT errors):
  travel                 the user flew somewhere: the offset changes for 2 days, everywhere
  workout                a very high heart rate while awake
  long_run               a 24-32k step day with a longer average stride
  nap                    a short afternoon sleep with is_nap true
  daily_update           Terra re-sends a Daily record for the same day with updated values
  rounding               sleep stages that add up to within 60 seconds

Run it with:   python plant_errors.py --seed 1 --level easy
(writes data/easy/seed_001/files/U01.json ... and data/easy/seed_001/key/answer_key.json)
"""

import argparse
import json
import random
import statistics
import sys
from datetime import timedelta
from pathlib import Path

import terra_data as td

DATA_DIR = Path(__file__).parent / "data"

ERROR_TYPES = ["implausible_reading", "summary_mismatch", "units_mixup",
               "sleep_total_mismatch", "timezone_shift", "duplicate_record"]
LOOKALIKE_KINDS = ["travel", "workout", "long_run", "nap", "daily_update", "rounding"]
ON_DAILY = {"implausible_reading", "summary_mismatch", "units_mixup", "timezone_shift",
            "workout", "long_run", "daily_update"}          # the rest go on a night's Sleep record

LEVELS = {
    # easy: big, obvious errors, at most one per user
    "easy": dict(error_counts=[0, 1, 1, 1, 1, 1], lookalikes=(1, 2), hr_shift=(15, 30), sleep_gap=(25, 60),
                 implausible="range", units="km", tz_shift="hours", duplicate="exact"),
    # hard: small or contextual errors, up to two per user, more look-alikes
    "hard": dict(error_counts=[0, 1, 2, 2, 1, 2], lookalikes=(2, 3), hr_shift=(3, 6), sleep_gap=(3, 8),
                 implausible="context", units="feet", tz_shift="one_hour", duplicate="reprocessed"),
}


class PlantFailed(Exception):
    pass


def batch_dir(level, seed):
    return DATA_DIR / level / f"seed_{seed:03d}"


def samples_of(record):
    return record["data"]["heart_rate_data"]["detailed"]["hr_samples"]


def recompute_summary(record):
    """What a device does: summarise the samples it has (so the summary agrees with them)."""
    bpms = [s["bpm"] for s in samples_of(record)]
    record["data"]["heart_rate_data"]["summary"].update(
        avg_hr_bpm=round(statistics.mean(bpms)), max_hr_bpm=max(bpms), min_hr_bpm=min(bpms))


def relabel(text, offset):
    """Same wall-clock time, different UTC offset: the classic 'wrong time zone' bug."""
    return td.iso(td.parse_time(text).replace(tzinfo=td.tz(offset)))


# ---------------------------------------------------------------- the errors

def plant_implausible_reading(rng, cfg, ctx, d):
    record, day = ctx["by_id"][f"daily-{d}"], ctx["world"]["days"][d]
    samples = samples_of(record)
    if cfg["implausible"] == "range":
        h = rng.choice([h for h in range(8, 21) if not day["samples"][h]["asleep"]])
        bpm = rng.choice([rng.randint(245, 300), rng.randint(4, 15)])
        why = "outside the human range"
    else:
        hours = [h for h in range(1, 23) if all(day["samples"][k]["asleep"] for k in (h - 1, h, h + 1))]
        if not hours:
            raise PlantFailed("no hour asleep on both sides")
        h = rng.choice(hours)
        bpm = rng.randint(140, 175)
        why = f"while the user was asleep, between readings of {samples[h - 1]['bpm']} and {samples[h + 1]['bpm']} bpm"
    samples[h]["bpm"] = bpm
    recompute_summary(record)
    return [record["id"]], (f"The hourly reading at {samples[h]['timestamp']} is {bpm} bpm, {why}: a sensor "
                            f"glitch. The summary was recomputed from the samples, so it agrees with them.")


def plant_summary_mismatch(rng, cfg, ctx, d):
    record = ctx["by_id"][f"daily-{d}"]
    summary = record["data"]["heart_rate_data"]["summary"]
    shift, avg = rng.randint(*cfg["hr_shift"]), summary["avg_hr_bpm"]
    options = []
    for sign in (1, -1):
        options.append(("avg_hr_bpm", avg + sign * shift))
        if summary["max_hr_bpm"] + sign * shift > avg + 2:
            options.append(("max_hr_bpm", summary["max_hr_bpm"] + sign * shift))
        if 35 <= summary["min_hr_bpm"] + sign * shift < avg - 2:
            options.append(("min_hr_bpm", summary["min_hr_bpm"] + sign * shift))
    field, new = rng.choice(options)
    old = summary[field]
    summary[field] = new
    return [record["id"]], (f"heart_rate_data.summary.{field} says {new}, but the hr_samples give {old} "
                            f"({new - old:+d} bpm).")


def plant_units_mixup(rng, cfg, ctx, d):
    record = ctx["by_id"][f"daily-{d}"]
    distance = record["data"]["distance_data"]
    old, steps = distance["distance_meters"], distance["steps"]
    if cfg["units"] == "km":
        new, unit = round(old / 1000, 2), "kilometres"
    else:
        new, unit = round(old * 3.28084), "feet"
    distance["distance_meters"] = new
    return [record["id"]], (f"distance_meters is {new}: the distance in {unit}, not meters ({old} m). "
                            f"That makes the stride {new / steps:.4f} m per step over {steps} steps.")


def plant_sleep_total_mismatch(rng, cfg, ctx, d):
    record = ctx["by_id"][f"sleep-{d}"]
    durations = record["data"]["sleep_durations_data"]
    gap = rng.randint(*cfg["sleep_gap"]) * 60 * rng.choice([1, -1])
    if rng.random() < 0.5:
        field = rng.choice(["duration_deep_sleep_state_seconds", "duration_REM_sleep_state_seconds"])
        durations["asleep"][field] += gap
        where = f"{field} was changed by {gap:+d} s, so deep + light + REM no longer equals the asleep total"
    else:
        durations["other"]["duration_in_bed_seconds"] += gap
        where = (f"duration_in_bed_seconds was changed by {gap:+d} s, so it no longer equals asleep + awake "
                 f"or end_time - start_time")
    return [record["id"]], f"Sleep durations don't add up: {where}."


def plant_timezone_shift(rng, cfg, ctx, d):
    record, home = ctx["by_id"][f"daily-{d}"], ctx["profile"]["home_offset"]
    if cfg["tz_shift"] == "hours":
        new = rng.choice(sorted({o for o in td.OFFSETS + [0] if abs(o - home) >= 180}))
    else:
        new = home + rng.choice([60, -60])          # a stale daylight-saving offset
    meta = record["data"]["metadata"]
    meta["start_time"], meta["end_time"] = relabel(meta["start_time"], new), relabel(meta["end_time"], new)
    for s in samples_of(record):
        s["timestamp"] = relabel(s["timestamp"], new)
    return [record["id"]], (f"The Daily record for {meta['start_time'][:10]} is stamped {td.offset_label(new)} "
                            f"instead of the user's {td.offset_label(home)}. The user did not travel: the records "
                            f"on both sides keep {td.offset_label(home)}, so this day's window is shifted by "
                            f"{(home - new) / 60:+g} h against its neighbours.")


def plant_duplicate_record(rng, cfg, ctx, d):
    original = ctx["by_id"][f"sleep-{d}"]
    session = dict(next(s for s in ctx["world"]["sessions"] if s["day"] == d and not s["nap"]))
    session["summary_id"] = td.hex_id(rng, 24)
    how = "an exact copy"
    if cfg["duplicate"] == "reprocessed":
        a, b = rng.choice([(rng.randint(-3, 3), rng.randint(1, 3)), (rng.randint(1, 3), rng.randint(-3, 3))])
        session["start"] += timedelta(minutes=a)
        session["end"] += timedelta(minutes=b)
        in_bed = round((session["end"] - session["start"]).total_seconds() / 60)
        awake = max(1, session["awake"] // 60 + rng.randint(-2, 2))
        deep = session["deep"] // 60 + rng.randint(-2, 2)
        rem = session["rem"] // 60 + rng.randint(-2, 2)
        asleep = in_bed - awake
        session.update(in_bed=in_bed * 60, awake=awake * 60, asleep=asleep * 60, deep=deep * 60, rem=rem * 60,
                       light=(asleep - deep - rem) * 60, avg_hr=session["avg_hr"] + rng.randint(-1, 1))
        how = f"a reprocessed copy (start {a:+d} min, end {b:+d} min, durations re-rounded)"
    copy = {"id": f"sleep-{d}-copy", "type": "sleep", "data": td.sleep_payload(session),
            "arrival": original["arrival"] + timedelta(hours=rng.randint(2, 9))}
    ctx["records"].append(copy)
    return [original["id"], copy["id"]], (f"The night starting {original['data']['metadata']['start_time']} "
                                          f"arrived twice: the second is {how} under a new summary_id, so the "
                                          f"night would be counted twice.")


ERRORS = {"implausible_reading": plant_implausible_reading, "summary_mismatch": plant_summary_mismatch,
          "units_mixup": plant_units_mixup, "sleep_total_mismatch": plant_sleep_total_mismatch,
          "timezone_shift": plant_timezone_shift, "duplicate_record": plant_duplicate_record}


# ---------------------------------------------------------------- the look-alikes

def lookalike(kind, rng, ctx, d):
    world, profile, by_id = ctx["world"], ctx["profile"], ctx["by_id"]
    if kind == "workout":
        day = world["days"][d]
        h = day["workout_hour"]
        return [f"daily-{d}"], (f"A hard workout: {day['samples'][h]['bpm']} bpm at {td.iso(day['samples'][h]['time'])}, "
                                f"while awake and below this user's maximum of about {profile['max_hr']} bpm.")
    if kind == "long_run":
        day = world["days"][d]
        return [f"daily-{d}"], (f"A long run: {day['steps']} steps and {day['distance_m']} m, an average stride "
                                f"of {day['distance_m'] / day['steps']:.2f} m.")
    if kind == "nap":
        nap = next(s for s in world["sessions"] if s["nap"])
        return [f"nap-{d}"], f"An afternoon nap from {td.iso(nap['start'])}, {nap['in_bed'] // 60} min, is_nap true."
    if kind == "daily_update":
        day, hours = world["days"][d], rng.randint(14, 20)
        early = {"id": f"daily-{d}-early", "type": "daily",
                 "data": td.daily_payload(day, hours, min(0.95, hours / 24 * rng.uniform(0.85, 1.1))),
                 "arrival": day["midnight"] + timedelta(hours=hours, minutes=rng.randint(5, 50))}
        ctx["records"].append(early)
        return [early["id"], f"daily-{d}"], (f"Terra sent the Daily record for {td.iso(day['midnight'])[:10]} twice: "
                                             f"an early version at {td.iso(early['arrival'])} with {hours} hours of "
                                             f"samples, then the full day. The later one replaces the earlier one.")
    if kind == "rounding":
        record = by_id[f"sleep-{d}"]
        change = rng.choice([60, -60])
        record["data"]["sleep_durations_data"]["asleep"]["duration_light_sleep_state_seconds"] += change
        return [record["id"]], (f"Deep + light + REM differ from the asleep total by {change:+d} s: provider "
                                f"rounding, within the 60-second tolerance.")
    raise ValueError(kind)


def travel_lookalike(ctx, travel):
    first, home, away = travel["first"], ctx["profile"]["home_offset"], travel["offset"]
    days = range(first - 1, first + travel["length"] + 1)
    ids = [f"daily-{d}" for d in days] + [f"sleep-{d}" for d in days]
    dates = [td.iso(ctx["world"]["days"][d]["midnight"])[:10] for d in range(first, first + travel["length"])]
    return ids, (f"The user travelled: {' and '.join(dates)} are in {td.offset_label(away)} instead of "
                 f"{td.offset_label(home)}, in both Daily and Sleep records, with normal local times.")


# ---------------------------------------------------------------- one user, one batch

def plant_file(rng, cfg, error_types, kinds):
    """Build one user's export with the given errors and look-alikes. Returns text + key."""
    profile = td.make_profile(rng)
    home = profile["home_offset"]
    free = {"daily": list(range(1, td.N_DAYS - 1)), "night": list(range(0, td.N_DAYS - 1))}
    travel = None
    if "travel" in kinds:
        first = rng.randint(2, td.N_DAYS - 4)           # away on days first and first+1
        travel = {"first": first, "length": 2,
                  "offset": rng.choice([o for o in td.OFFSETS if 180 <= abs(o - home) <= 600])}
        busy = set(range(first - 1, first + 3))
        free = {k: [d for d in v if d not in busy] for k, v in free.items()}
    for pool in free.values():
        rng.shuffle(pool)

    def take(name):
        pool = free["daily" if name in ON_DAILY else "night"]
        if not pool:
            raise PlantFailed(f"no free day for {name}")
        return pool.pop()

    error_days = [(t, take(t)) for t in error_types]
    look_days = [(k, take(k)) for k in kinds if k != "travel"]
    days = dict(look_days)
    world = td.build_world(rng, profile, travel=travel, workout_day=days.get("workout"),
                           long_run_day=days.get("long_run"), nap_day=days.get("nap"))
    records = td.build_records(rng, world)
    ctx = {"profile": profile, "world": world, "records": records, "by_id": {r["id"]: r for r in records}}

    looks = [(k, *lookalike(k, rng, ctx, d)) for k, d in look_days]
    if travel:
        looks.append(("travel", *travel_lookalike(ctx, travel)))
    errors = [(t, *ERRORS[t](rng, cfg, ctx, d)) for t, d in error_days]

    export, refs = td.make_export(profile, records)
    def entries(items, prefix, label):
        out = [{label: kind, "refs": sorted(refs[i] for i in ids), "description": text} for kind, ids, text in items]
        out.sort(key=lambda e: e["refs"])
        for n, e in enumerate(out, start=1):
            e["id"] = f"{prefix}{n:02d}"
        return out
    key = {"errors": entries(errors, "E", "type"), "lookalikes": entries(looks, "L", "kind"),
           "home_offset": td.offset_label(home), "provider": profile["provider"]}
    return {"text": td.render(export), "key": key}


def build_batch(seed, level, n_files=6):
    """A batch: n_files users with errors spread evenly over the error types."""
    cfg = LEVELS[level]
    rng = random.Random(f"wearable-auditor/{level}/{seed}")
    counts = (cfg["error_counts"] * n_files)[:n_files]
    rng.shuffle(counts)
    pool = []
    while len(pool) < sum(counts):
        block = ERROR_TYPES[:]
        rng.shuffle(block)
        pool += block
    files = []
    for count in counts:
        types = pool[:count]
        del pool[:count]
        if len(types) == 2 and types[0] == types[1]:     # one user never gets the same error twice
            types[1] = next(t for t in ERROR_TYPES if t != types[0])
        kinds = rng.sample(LOOKALIKE_KINDS, rng.randint(*cfg["lookalikes"]))
        for _attempt in range(50):
            try:
                files.append(plant_file(random.Random(rng.random()), cfg, types, kinds))
                break
            except PlantFailed:
                continue
        else:
            raise RuntimeError("could not plant this file")
    rng.shuffle(files)
    names = [f"U{i:02d}" for i in range(1, n_files + 1)]
    return {"files": {n: f["text"] for n, f in zip(names, files)},
            "key": {"level": level, "seed": seed, "files": {n: f["key"] for n, f in zip(names, files)}}}


def write_batch(batch, folder):
    folder = Path(folder)
    (folder / "files").mkdir(parents=True, exist_ok=True)
    (folder / "key").mkdir(exist_ok=True)
    # Start clean: files or findings left from an earlier, larger batch must never be read with this key.
    for old in [*(folder / "files").glob("*.json"), *folder.glob("findings_*.json")]:
        old.unlink()
    for name, text in batch["files"].items():
        (folder / "files" / f"{name}.json").write_text(text, encoding="utf-8")
    (folder / "key" / "answer_key.json").write_text(json.dumps(batch["key"], indent=2), encoding="utf-8")


def load_files(folder):
    """What a detector may read: the exports only, never the key."""
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted((Path(folder) / "files").glob("*.json"))}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Build one batch of exports with planted errors.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--level", choices=sorted(LEVELS), default="easy")
    parser.add_argument("--files", type=int, default=6)
    args = parser.parse_args()
    folder = batch_dir(args.level, args.seed)
    batch = build_batch(args.seed, args.level, args.files)
    write_batch(batch, folder)
    for name, entry in batch["key"]["files"].items():
        planted = ", ".join(f"{e['type']} {'/'.join(e['refs'])}" for e in entry["errors"]) or "clean"
        looks = ", ".join(la["kind"] for la in entry["lookalikes"]) or "none"
        print(f"{name}: errors [{planted}]  look-alikes [{looks}]")
    print(f"\nWrote {folder}")


if __name__ == "__main__":
    main()
