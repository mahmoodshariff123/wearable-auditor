"""
claude_detector.py - Detectors (b) and (c): Claude audits one user's export.

Two modes, identical except for ONE thing, so any difference in the results
comes from that thing:

    claude        Claude reads the export and reports errors (no tools
                  except submit_findings)
    claude_calc   the same, plus a calculator tool for exact arithmetic

The agent loop (manual, so every step is logged and capped):
    1. Send the export, the instructions and the tools.
    2. Claude replies with tool calls: calculate (we run it here, safely)
       or submit_findings (its final answer).
    3. Send back calculator results; repeat until it submits.

Claude never sees the answer key: only the export text.

Run it with:   python claude_detector.py data/easy/seed_001 --calculator
It prints a cost estimate and stops; add --yes to spend money.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import calculator

MODEL = "claude-opus-5-5"
EFFORT = "medium"      # how hard Claude thinks: low, medium, high, xhigh or max (set explicitly)
MAX_TOKENS = 16000     # the most Claude may write in one reply
MAX_TURNS = 12         # safety limit for the calculator loop
KEY_FILE = Path.home() / ".fraud-detective" / "anthropic_api_key.txt"   # saved by the Fraud Detective project

# US$ per million tokens: input, output, cache read. Cache writes cost 1.25 x input.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
# Models that support server-side fallbacks (if Claude declines, another model answers).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}
# Rough tokens per export, used only for the estimate printed BEFORE a paid run:
# (input, cache_write, cache_read, output). Measured in a 2-file Haiku 5.5 pilot (hard level).
ESTIMATE_TOKENS = {"claude": (15700, 0, 0, 7100), "claude_calc": (10, 16500, 33000, 8000)}

ERROR_TYPES = ["implausible_reading", "summary_mismatch", "units_mixup", "sleep_total_mismatch",
               "timezone_shift", "duplicate_record", "other"]

SYSTEM_PROMPT = """You check wearable health data for data-quality errors before an app or an AI assistant uses it.

You will get one user's export: about ten days of Daily and Sleep records in Terra's Unified API format (data models version 2022-03-16), in the order the webhooks arrived. Every record has a ref such as D-04 or S-07; the Terra payload is in its "data" field.

How the data works:
- Units: distance in meters, durations in seconds, heart rate in beats per minute. Times are ISO-8601 with the user's local UTC offset.
- A Daily record covers one local calendar day, midnight to midnight. heart_rate_data.summary avg_hr_bpm, max_hr_bpm and min_hr_bpm are computed from the hourly hr_samples in the same record (the average rounded to a whole number). resting_hr_bpm is measured separately.
- In a Sleep record, deep + light + REM add up to duration_asleep_state_seconds, and asleep + awake add up to duration_in_bed_seconds, which equals end_time minus start_time. A Sleep record's heart_rate_data is measured separately from the Daily samples.
- The user lives in one time zone, and no time zone in this data changes its UTC offset on these dates.

These kinds of errors occur:
- implausible_reading: a heart-rate reading that cannot be real: outside the human range (about 30-220 bpm), or more than 50 bpm above the readings on both sides while the user is in a main sleep session
- summary_mismatch: a Daily summary value (avg_hr_bpm, max_hr_bpm or min_hr_bpm) that does not match the hr_samples
- units_mixup: a distance not recorded in meters (for example kilometres or feet), which shows as an impossible stride: distance_meters / steps outside about 0.3-1.4 m
- sleep_total_mismatch: sleep durations that do not add up as described above
- timezone_shift: a record stamped with the wrong UTC offset, out of line with the records around it
- duplicate_record: the same sleep session delivered twice under different summary_ids, so it would be counted twice
- other: any other data-quality problem

These are NOT errors, so do not report them:
- Updates: Terra may send a Daily record for the same day again (same start_time and end_time) with updated values; the later one replaces the earlier one.
- Travel: the offset changes for two or more consecutive days, in both Daily and Sleep records, with normal local times.
- Naps: a short daytime sleep session with is_nap true.
- Workouts: a high heart rate (up to about 200 bpm) while the user is awake.
- Long runs: a day with many steps and a longer average stride (up to about 1.4 m per step).
- Rounding: sleep durations that differ by up to 60 seconds.

A file may contain no errors, one, or several. Report an error only when you can point to the values that show it. Report each error once, and give the refs of every record involved.

For every finding, list in values_cited the values you relied on, exactly as they appear in the data (not values you computed), each with the record's ref and the field path inside "data", such as heart_rate_data.detailed.hr_samples[3].bpm or metadata.start_time.

When you have finished, call submit_findings once with all your findings (an empty list if there are none)."""

CALCULATOR_PROMPT = """

You have a calculate tool for exact arithmetic. Use it to check averages, sums, strides and durations instead of working them out in your head. You can send many expressions in one call."""

FINDINGS_SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "refs": {"type": "array", "items": {"type": "string"},
                             "description": "Refs of every record involved, e.g. D-04, S-07."},
                    "error_type": {"type": "string", "enum": ERROR_TYPES},
                    "explanation": {"type": "string", "description": "One or two sentences with the values."},
                    "values_cited": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "ref": {"type": "string"},
                                "field": {"type": "string", "description": "Path inside data, e.g. distance_data.steps"},
                                "value": {"type": "string", "description": "The value exactly as it appears."},
                            },
                            "required": ["ref", "field", "value"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["refs", "error_type", "explanation", "values_cited"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["findings"],
    "additionalProperties": False,
}

SUBMIT_TOOL = {
    "name": "submit_findings",
    "description": "Submit every data-quality error you found in the export, or an empty list if there are none. "
                   "Call it exactly once, when your review is complete.",
    "strict": True,
    "input_schema": FINDINGS_SCHEMA,
}
CALCULATE_TOOL = {
    "name": "calculate",
    "description": "Evaluate arithmetic expressions exactly and get each result back. Supports numbers, "
                   "+ - * / ** and brackets, and round(), abs(), sum([...]), min(), max(). Write numbers "
                   "without thousands separators, e.g. 'sum([62, 64, 61]) / 3' or '6840.5 / 9120'.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {"expressions": {"type": "array", "items": {"type": "string"}}},
        "required": ["expressions"],
        "additionalProperties": False,
    },
}


def load_saved_key():
    """If this terminal has no key set, use the one saved by Fraud Detective's set_key.py (if any)."""
    if not os.environ.get("ANTHROPIC_API_KEY") and KEY_FILE.exists():
        os.environ["ANTHROPIC_API_KEY"] = KEY_FILE.read_text(encoding="utf-8").strip()


def add_usage(totals, usage):
    totals["input"] += getattr(usage, "input_tokens", 0) or 0
    totals["output"] += getattr(usage, "output_tokens", 0) or 0
    totals["cache_write"] += getattr(usage, "cache_creation_input_tokens", 0) or 0
    totals["cache_read"] += getattr(usage, "cache_read_input_tokens", 0) or 0


def cost_usd(totals, model=MODEL):
    price_in, price_out, price_cache_read = PRICES[model]
    dollars = (price_in * (totals["input"] + 1.25 * totals["cache_write"])
               + price_cache_read * totals["cache_read"] + price_out * totals["output"]) / 1_000_000
    return round(dollars, 5)


def estimate_cost(detector, n_files, model=MODEL):
    i, w, r, o = ESTIMATE_TOKENS[detector]
    return n_files * cost_usd({"input": i, "cache_write": w, "cache_read": r, "output": o}, model)


def clean_findings(raw):
    """Keep only well-formed findings (strict tools make this a formality)."""
    out = []
    for f in (raw or {}).get("findings", []) if isinstance(raw, dict) else []:
        if not isinstance(f, dict):
            continue
        cited = []
        for c in f.get("values_cited") or []:
            if isinstance(c, dict) and c.get("value") is not None:
                cited.append({"ref": str(c.get("ref", "")).strip().upper(), "field": str(c.get("field", "")).strip(),
                              "value": str(c["value"]).strip()})
        error_type = f.get("error_type")
        out.append({
            "refs": [str(r).strip().upper() for r in f.get("refs") or []],
            "error_type": error_type if error_type in ERROR_TYPES else "other",
            "explanation": str(f.get("explanation", "")),
            "values_cited": cited,
        })
    return out


def review(export_text, client, calculator_on=False, model=MODEL, effort=EFFORT, log=print):
    """Let Claude audit one export. Returns findings plus a log of every step and the cost."""
    tools = [CALCULATE_TOOL, SUBMIT_TOOL] if calculator_on else [SUBMIT_TOOL]
    system = SYSTEM_PROMPT + (CALCULATOR_PROMPT if calculator_on else "")
    messages = [{"role": "user", "content": f"Please audit this export.\n\n<export>\n{export_text}</export>"}]
    totals = {"input": 0, "output": 0, "cache_write": 0, "cache_read": 0}
    steps, served_by = [], set()
    reminded, turn = False, 0

    def record(kind, text):
        steps.append({"kind": kind, "text": text})
        log(f"  [{kind}] {text if len(text) < 300 else text[:300] + ' ...'}")

    def finish(findings=None, error=None):
        return {"findings": findings or [], "error": error, "steps": steps, "turns": turn + 1,
                "tokens": totals, "cost_usd": cost_usd(totals, model), "model": model,
                "effort": effort, "served_by": sorted(served_by)}

    for turn in range(MAX_TURNS):
        request = dict(model=model, max_tokens=MAX_TOKENS, system=system, tools=tools, messages=messages,
                       thinking={"type": "adaptive", "display": "summarized"},
                       output_config={"effort": effort})
        if calculator_on:
            request["cache_control"] = {"type": "ephemeral"}   # re-sent history is billed at the cache price
        if model in FALLBACK_MODELS:
            request["betas"] = ["server-side-fallback-2026-07-01"]
            request["fallbacks"] = "default"                    # if Claude declines, another model answers
        response = client.beta.messages.create(**request)
        add_usage(totals, response.usage)
        served_by.add(getattr(response, "model", model))

        if response.stop_reason == "refusal":
            return finish(error="Claude declined this request.")
        if response.stop_reason == "max_tokens":
            return finish(error="Reply was cut off (max_tokens).")

        for block in response.content:
            if block.type == "thinking" and getattr(block, "thinking", ""):
                record("thinking", block.thinking.strip())
            elif block.type == "text" and block.text.strip():
                record("says", block.text.strip())

        messages.append({"role": "assistant", "content": response.content})   # keep the whole reply
        calls = [b for b in response.content if b.type == "tool_use"]
        if not calls:
            if reminded:
                return finish(error="Claude stopped without submitting findings.")
            reminded = True
            messages.append({"role": "user", "content": "Please finish by calling submit_findings."})
            continue

        results, submitted = [], None
        for call in calls:
            if call.name == "submit_findings":
                submitted = clean_findings(call.input)
                record("submit", f"{len(submitted)} finding(s)")
                continue
            if call.name == "calculate" and calculator_on:
                expressions = call.input.get("expressions") if isinstance(call.input, dict) else None
                output, is_error = calculator.run(expressions)
                record("calculate", output)
            else:
                output, is_error = f"Error: unknown tool {call.name}", True
                record("error", output)
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": output, "is_error": is_error})
        if submitted is not None:
            return finish(findings=submitted)
        messages.append({"role": "user", "content": results})

    return finish(error=f"No findings submitted after {MAX_TURNS} turns.")


def make_client():
    import anthropic   # imported here, so the offline tests and the demo run without it
    load_saved_key()
    return anthropic.Anthropic()   # finds ANTHROPIC_API_KEY or an `ant auth login` sign-in by itself


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from plant_errors import load_files
    parser = argparse.ArgumentParser(description="Let Claude audit the exports in one batch folder.")
    parser.add_argument("folder")
    parser.add_argument("--calculator", action="store_true", help="give Claude the calculator tool")
    parser.add_argument("--files", nargs="*", help="only these files, e.g. U01 U02")
    parser.add_argument("--model", default=MODEL, choices=sorted(PRICES))
    parser.add_argument("--effort", default=EFFORT, choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--yes", action="store_true", help="really call the API (costs money)")
    args = parser.parse_args()

    folder = Path(args.folder)
    detector = "claude_calc" if args.calculator else "claude"
    files = load_files(folder)
    if args.files:
        files = {name: t for name, t in files.items() if name in args.files}
    estimate = estimate_cost(detector, len(files), args.model)
    print(f"{detector} on {len(files)} file(s) with {args.model} (effort {args.effort}): "
          f"estimated cost about ${estimate:.2f}")
    if not args.yes:
        print("Nothing was sent. Add --yes to run it.")
        return

    import anthropic
    client = make_client()
    out_file = folder / f"findings_{detector}.json"
    results = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
    for name, text in files.items():
        print(f"\n=== {name} ===")
        try:
            results[name] = review(text, client, args.calculator, args.model, args.effort)
        except anthropic.AuthenticationError:
            print("The API rejected the key. Create a new key and save it again.")
            break
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as error:
            print(f"API problem, stopping: {error}")
            break
        out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")   # save after every file
        r = results[name]
        print(f"  -> {len(r['findings'])} finding(s), {r['turns']} turn(s), ${r['cost_usd']:.4f}")
    print(f"\nSaved to {out_file}. Score it: python score.py {folder} {detector}")


if __name__ == "__main__":
    main()
