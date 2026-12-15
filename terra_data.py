"""
terra_data.py - Stage 1: invent a wearable user and their clean data, in Terra's format.

Every record is a Terra Unified API payload (data models version 2022-03-16),
Daily or Sleep, with field names taken from Terra's documentation:
https://docs.tryterra.co/reference/health-and-fitness-api/data-models

All data is synthetic. First one consistent "true" world is simulated (where
the user is, when they sleep, their heart rate each hour, their steps), then
every payload is computed from it. So a clean export passes these checks
exactly, and any inconsistency a detector finds is either planted or invented:

  * Daily: avg/max/min_hr_bpm summarise the hourly hr_samples of the record
  * Daily: distance_meters / steps is a human stride (about 0.6-0.85 m walking)
  * Daily: start_time and end_time are local midnights in the user's UTC offset
  * Sleep: deep + light + REM = asleep; asleep + awake = in bed = end - start
  * Sleep: main sleep sessions never overlap; naps are marked is_nap

Run it with:   python terra_data.py --seed 7      (prints one clean export)
"""

import argparse
import json
import random
import statistics
import sys
from datetime import date, datetime, time, timedelta, timezone

N_DAYS = 10
FIRST_DATE = date(2026, 11, 2)      # after the October/November daylight-saving changes
PROVIDERS = ["GARMIN", "FITBIT", "POLAR", "SUUNTO", "WITHINGS", "COROS"]
# UTC offsets in minutes: India, UK, US East, Central Europe, Japan, US West, UAE, Singapore.
# None of them changes in November, so a correct export only changes offset when the user travels.
OFFSETS = [330, 0, -300, 60, 540, -480, 240, 480]


# ---------------------------------------------------------------- time helpers

def tz(minutes):
    return timezone(timedelta(minutes=minutes))


def iso(moment):
    return moment.isoformat()                      # 2026-11-05T00:00:00+05:30


def parse_time(text):
    return datetime.fromisoformat(text)


def offset_minutes(text):
    return int(parse_time(text).utcoffset().total_seconds() // 60)


def offset_label(minutes):
    sign = "+" if minutes >= 0 else "-"
    return f"{sign}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}"


def hex_id(rng, n):
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


# ---------------------------------------------------------------- the true world

def make_profile(rng):
    age = rng.randint(22, 58)
    return {
        "user_id": "-".join(hex_id(rng, n) for n in (8, 4, 4, 4, 12)),
        "provider": rng.choice(PROVIDERS),
        "age": age,
        "max_hr": 220 - age,                          # age-predicted maximum heart rate
        "rest_hr": rng.randint(50, 70),
        "stride_m": rng.uniform(0.66, 0.82),
        "base_steps": rng.randint(5000, 12000),
        "bedtime": rng.randint(22 * 60 + 15, 24 * 60 + 20),   # minutes after the evening's midnight
        "time_in_bed": rng.randint(400, 490),                 # minutes
        "home_offset": rng.choice(OFFSETS),
        "first_date": FIRST_DATE + timedelta(days=rng.randrange(21)),
    }


def make_session(rng, profile, day, start, end, nap=False):
    """One sleep session. Durations are whole minutes, so the totals add up exactly."""
    in_bed = round((end - start).total_seconds() / 60)
    awake = rng.randint(1, 4) if nap else round(in_bed * rng.uniform(0.05, 0.12))
    asleep = in_bed - awake
    deep = round(asleep * (rng.uniform(0.0, 0.10) if nap else rng.uniform(0.13, 0.22)))
    rem = 0 if nap else round(asleep * rng.uniform(0.18, 0.25))
    return {"day": day, "nap": nap, "start": start, "end": end, "summary_id": hex_id(rng, 24),
            "in_bed": in_bed * 60, "awake": awake * 60, "asleep": asleep * 60,
            "deep": deep * 60, "rem": rem * 60, "light": (asleep - deep - rem) * 60,
            "avg_hr": profile["rest_hr"] + rng.randint(1, 5), "min_hr": profile["rest_hr"] - rng.randint(2, 5)}


def build_world(rng, profile, n_days=N_DAYS, travel=None, workout_day=None, long_run_day=None, nap_day=None):
    """Simulate n_days of one user's life. The optional arguments add innocent look-alikes."""
    offsets = [profile["home_offset"]] * n_days
    if travel:
        for d in range(travel["first"], travel["first"] + travel["length"]):
            offsets[d] = travel["offset"]

    def midnight(d):
        return datetime.combine(profile["first_date"] + timedelta(days=d), time(), tz(offsets[max(d, 0)]))

    # Night d starts on the evening of day d (night -1 ends on the morning of day 0).
    sessions = []
    for d in range(-1, n_days):
        start = midnight(d) + timedelta(minutes=profile["bedtime"] + rng.randint(-35, 35))
        end = start + timedelta(minutes=profile["time_in_bed"] + rng.randint(-45, 35))
        sessions.append(make_session(rng, profile, d, start, end))
    if nap_day is not None:
        start = midnight(nap_day) + timedelta(minutes=13 * 60 + 30 + rng.randint(0, 60))
        sessions.append(make_session(rng, profile, nap_day, start,
                                     start + timedelta(minutes=rng.randint(20, 45)), nap=True))
    windows = [(s["start"], s["end"]) for s in sessions]

    days = []
    for d in range(n_days):
        samples = []
        for h in range(24):
            moment = midnight(d) + timedelta(hours=h)
            asleep = any(start <= moment < end for start, end in windows)
            bpm = profile["rest_hr"] + (rng.randint(-3, 6) if asleep else rng.randint(9, 38))
            samples.append({"time": moment, "bpm": bpm, "asleep": asleep})
        steps = round(profile["base_steps"] * rng.uniform(0.6, 1.35))
        stride = profile["stride_m"] * rng.uniform(0.97, 1.03)
        workout_hour = None
        if d == long_run_day:                 # a long run: many steps, longer average stride
            steps, stride = rng.randint(24000, 32000), rng.uniform(0.92, 1.08)
        if d == workout_day:                  # a hard workout while awake, below the user's maximum
            hours = [h for h in range(6, 21) if not any(samples[k]["asleep"] for k in (h - 1, h, h + 1))]
            workout_hour = rng.choice(hours)
            samples[workout_hour]["bpm"] = rng.randint(round(0.8 * profile["max_hr"]), profile["max_hr"] - 5)
        bpms = [s["bpm"] for s in samples]
        days.append({"day": d, "midnight": midnight(d), "samples": samples, "steps": steps,
                     "distance_m": round(steps * stride, 1), "workout_hour": workout_hour,
                     "resting_hr": max(min(bpms), profile["rest_hr"] + rng.randint(-1, 2))})
    return {"profile": profile, "offsets": offsets, "days": days, "sessions": sessions}


# ---------------------------------------------------------------- Terra payloads

def hr_summary(bpms, resting):
    return {"avg_hr_bpm": round(statistics.mean(bpms)), "max_hr_bpm": max(bpms),
            "min_hr_bpm": min(bpms), "resting_hr_bpm": resting}


def daily_payload(day, hours=24, share_of_steps=1.0):
    """A Terra Daily payload. hours < 24 makes an early version sent before the day ended."""
    samples = day["samples"][:hours]
    return {
        "metadata": {"start_time": iso(day["midnight"]), "end_time": iso(day["midnight"] + timedelta(days=1)),
                     "timestamp_localization": 1, "upload_type": 1},
        "heart_rate_data": {
            "summary": hr_summary([s["bpm"] for s in samples], day["resting_hr"]),
            "detailed": {"hr_samples": [{"timestamp": iso(s["time"]), "bpm": s["bpm"]} for s in samples]},
        },
        "distance_data": {"steps": round(day["steps"] * share_of_steps),
                          "distance_meters": round(day["distance_m"] * share_of_steps, 1)},
        "device_data": {},
    }


def sleep_payload(s):
    """A Terra Sleep payload."""
    return {
        "metadata": {"start_time": iso(s["start"]), "end_time": iso(s["end"]), "summary_id": s["summary_id"],
                     "is_nap": s["nap"], "timestamp_localization": 1, "upload_type": 1},
        "sleep_durations_data": {
            "asleep": {"duration_asleep_state_seconds": s["asleep"],
                       "duration_deep_sleep_state_seconds": s["deep"],
                       "duration_light_sleep_state_seconds": s["light"],
                       "duration_REM_sleep_state_seconds": s["rem"]},
            "awake": {"duration_awake_state_seconds": s["awake"]},
            "other": {"duration_in_bed_seconds": s["in_bed"]},
        },
        "heart_rate_data": {"summary": {"avg_hr_bpm": s["avg_hr"], "min_hr_bpm": s["min_hr"]}},
        "device_data": {},
    }


def build_records(rng, world):
    """One record per webhook, each with the time it arrived. Ids are internal; refs come later."""
    records = []
    for day in world["days"]:
        records.append({"id": f"daily-{day['day']}", "type": "daily", "data": daily_payload(day),
                        "arrival": day["midnight"] + timedelta(days=1, minutes=rng.randint(5, 90))})
    for s in world["sessions"]:
        records.append({"id": f"{'nap' if s['nap'] else 'sleep'}-{s['day']}", "type": "sleep",
                        "data": sleep_payload(s), "arrival": s["end"] + timedelta(minutes=rng.randint(10, 60))})
    return records


def make_export(profile, records):
    """Sort by arrival and number the records D-01.. and S-01.. Returns (export, internal id -> ref)."""
    refs, counts, out = {}, {"daily": 0, "sleep": 0}, []
    for r in sorted(records, key=lambda r: r["arrival"]):
        counts[r["type"]] += 1
        ref = f"{'D' if r['type'] == 'daily' else 'S'}-{counts[r['type']]:02d}"
        refs[r["id"]] = ref
        out.append({"ref": ref, "type": r["type"], "data": r["data"]})
    user = {"user_id": profile["user_id"], "provider": profile["provider"], "reference_id": None}
    return {"user": user, "records": out}, refs


def render(export):
    """The export as JSON text, one record per line (what every detector reads)."""
    rows = [json.dumps(r, separators=(",", ":")) for r in export["records"]]
    lines = ["{", f' "user": {json.dumps(export["user"])},', ' "records": [']
    lines += ["  " + row + ("," if i < len(rows) - 1 else "") for i, row in enumerate(rows)]
    return "\n".join(lines + [" ]", "}"]) + "\n"


def clean_export(seed):
    rng = random.Random(seed)
    profile = make_profile(rng)
    export, _ = make_export(profile, build_records(rng, build_world(rng, profile)))
    return export


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Print one clean synthetic export in Terra's format.")
    parser.add_argument("--seed", type=int, default=7)
    print(render(clean_export(parser.parse_args().seed)))


if __name__ == "__main__":
    main()
