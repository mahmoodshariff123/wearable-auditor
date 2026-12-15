# Wearable Data Auditor

**Can an AI catch the errors in wearable health data before an app, or an AI assistant, relies on it?**

**[Live demo: wearable-auditor-shariff.streamlit.app](https://wearable-auditor-shariff.streamlit.app/)**

Health apps and AI assistants increasingly read smartwatch data through unified health-data APIs. If that data has a units mix-up, a day stamped with the wrong time zone, or one night of sleep delivered twice, every chart, score and piece of advice built on it is wrong, and an AI assistant will repeat it confidently.

Wearable Data Auditor is a benchmark that measures this. It writes ten days of synthetic wearable data per user in the **[Terra Unified API](https://docs.tryterra.co/reference/health-and-fitness-api/data-models) Daily and Sleep format**, hides known data-quality errors in it (plus innocent look-alikes that only *seem* wrong), and scores three detectors against a hidden answer key:

| Detector | What it is |
|---|---|
| **Rule checker** | Hand-written thresholds and consistency checks. No AI. |
| **Claude, reading** | Claude audits the export on its own (Claude Haiku 5.5). |
| **Claude + calculator** | The *same* prompt plus one tool: a safe calculator. Nothing else changes, so any difference comes from the tool. |

The [live demo](https://wearable-auditor-shariff.streamlit.app/) (or `streamlit run app.py`) replays saved runs and never calls the API.

*An independent portfolio project, not affiliated with Terra. All users and data are synthetic.*

![The demo's Results tab: scores for each detector at both levels](docs/demo.png)

## Results

Measured on 15 December 2026 with fresh batches. Every number is in [`results/summary.md`](results/summary.md); the raw runs (exports, answer keys, findings, token counts, Claude's reasoning summaries) are in `results/`.

**Main run: Claude Haiku 5.5**, effort medium, 5 batches x 4 users per level = 40 users (400 user-days, 40 planted errors, 79 look-alikes), total cost **$0.41**:

| Level | Detector | Recall | Precision | Look-alike false alarms | Hallucinated per user | Misquoted values | Cost per user |
|---|---|---|---|---|---|---|---|
| easy | Rule checker | 100% | 95% ± 11 | 1 of 28 | 0.00 | 0% | free |
| easy | Claude, reading | 100% | 100% | 0 of 28 | 0.00 | 0% | $0.0042 |
| easy | Claude + calculator | 100% | 100% | 0 of 28 | 0.00 | 0% | $0.0055 |
| hard | Rule checker | 100% | 100% | 0 of 51 | 0.00 | 0% | free |
| hard | Claude, reading | 100% | 100% | 0 of 51 | 0.00 | 0% | $0.0044 |
| hard | Claude + calculator | 100% | 100% | 0 of 51 | 0.00 | 0% | $0.0063 |

**Rule checker at scale** (free), 20 batches x 6 users per level = 240 users and 260 planted errors: 100% recall, 100% precision, no false alarms.

What the numbers say:

1. **Claude Haiku 5.5 caught all 40 planted errors**, including the ones that need context, for example: *"The 02:00 heart-rate sample of 161 bpm is 107 bpm above the neighbouring 54 bpm readings on both sides, during the main sleep session S-06"*, a day stamped -09:00 among records at -08:00 (a one-hour, daylight-saving-style error), and a night re-delivered a minute off under a new `summary_id`.
2. **No false alarms and no invented evidence from Claude.** None of the 79 look-alikes (travel, naps, workouts, long runs, Terra re-sending a Daily record, rounding) was flagged, and all 311 values Claude cited were found in the export.
3. **The only false alarm came from the rules, and it shows why context matters.** In one easy file the user came home from a trip in +00:00, and the planted error stamped the very next day +00:00 as well. The rule checker compares each day only with the days on either side, so the correct return day also looked like the odd one out and was flagged. Claude also read the Sleep records (back on -05:00) and flagged only the wrong day. The rule can be patched for this case, but only after someone has seen it; I left it as written.
4. **The calculator changed nothing here.** Claude used it for 34 of 40 users, with the same scores at about a third more cost. The planted errors are large next to the 1 bpm and 60 s tolerances, so careful reading was enough.
5. **About $0.004 per user per 10 days of data** with Haiku 5.5 (about 15,000 input and 5,600 output tokens, thinking included). Rules are free and instant, so the practical design is rules on every record, with an LLM to explain flagged records and to look at the cases fixed rules don't express: the same triage pattern as my [Fraud Detective](https://github.com/mahmoodshariff123/fraud-detective) project.

Haiku 5.5 hit the ceiling at both levels, so this benchmark cannot yet separate the two Claude detectors; a harder level is the next step (see Limitations). The Claude samples are small (40 users each), so a difference of one error is within the noise.

## What an export looks like

One user, ten days, one record per webhook in arrival order. Every record gets a ref (`D-04`, `S-07`) so a finding can be checked against the answer key without guessing; the Terra payload sits under `data`:

```text
{"ref":"S-01","type":"sleep","data":{"metadata":{"start_time":"2026-11-19T21:59:00+00:00","end_time":"2026-11-20T06:23:00+00:00",
   "summary_id":"aeeb975729fae923d5a4fd12","is_nap":false,...},
 "sleep_durations_data":{"asleep":{"duration_asleep_state_seconds":28320,"duration_deep_sleep_state_seconds":5400,
   "duration_light_sleep_state_seconds":16980,"duration_REM_sleep_state_seconds":5940},
   "awake":{"duration_awake_state_seconds":1920},"other":{"duration_in_bed_seconds":30240}},...}}
{"ref":"D-01","type":"daily","data":{"metadata":{"start_time":"2026-11-20T00:00:00+00:00","end_time":"2026-11-21T00:00:00+00:00",...},
 "heart_rate_data":{"summary":{"avg_hr_bpm":82,"max_hr_bpm":106,"min_hr_bpm":65,"resting_hr_bpm":67},
   "detailed":{"hr_samples":[{"timestamp":"2026-11-20T00:00:00+00:00","bpm":65}, ... 24 hourly samples]}},
 "distance_data":{"steps":10834,"distance_meters":8028.5},"device_data":{}}}
```

The sleep record comes first because its webhook arrives in the morning, the Daily record at midnight. Here deep + light + REM = 28,320 s asleep, plus 1,920 s awake = 30,240 s in bed = 21:59 to 06:23; 8,028.5 m over 10,834 steps is a 0.74 m stride.

`python terra_data.py --seed 7` prints a full clean export.

## What is planted

| Errors (must be caught) | Innocent look-alikes (must NOT be flagged) |
|---|---|
| a heart-rate reading no human produces (a sensor glitch) | a hard workout: a very high heart rate while awake |
| a Daily summary (avg/max/min HR) that disagrees with its own samples | Terra re-sending a Daily record for the same day with updated values (the later one wins) |
| distance in kilometres or feet instead of meters | a long run: 24-32k steps and a longer average stride |
| sleep stage or in-bed durations that don't add up | sleep stages off by up to 60 seconds (provider rounding) |
| one day stamped with the wrong UTC offset, though the user never moved | real travel: the offset changes for two days, in every record |
| the same night's sleep delivered twice under two `summary_id`s | an afternoon nap (`is_nap: true`) |

Two difficulty levels:

* **easy**: big errors (a 245-300 bpm or 4-15 bpm reading, a 15-30 bpm summary gap, kilometres, an offset off by 3+ hours, an exact duplicate), at most one per user, one or two look-alikes.
* **hard**: small or contextual errors (a 140-175 bpm reading in the middle of the night between two sleeping readings, a 3-6 bpm summary gap, feet, an offset off by one hour like a stale daylight-saving setting, a re-processed duplicate a few minutes off with re-rounded durations), up to two per user, two or three look-alikes.

## What is measured

| Measure | Meaning |
|---|---|
| Recall (catch rate) | planted errors caught / planted errors |
| Precision | findings that point at a real error / all findings |
| Type correct | caught errors given the right error type |
| Look-alike false alarms | innocent look-alikes flagged / look-alikes planted |
| Hallucinated per user | findings that match nothing planted (clean data passes every check exactly) |
| Clean users flagged | users with no errors that still got a finding |
| Misquoted values | evidence values that are *not* in the export at the cited record (fabricated evidence) |
| Cost per user | US$, from the API's own token counts |

Every experiment builds **fresh batches** from new seeds and reports **mean ± standard deviation across batches**, so one lucky batch can't decide the story.

## How it works

```
terra_data.py     one consistent simulated user -> Terra Daily + Sleep payloads, in webhook order
      |
plant_errors.py   plant errors + look-alikes, shuffle users, number records D-01.. S-01..
      |                 files/U01.json ...      (what detectors read)
      |                 key/answer_key.json     (only score.py reads it)
      v
rule_checker.py | claude_detector.py (reading / + calculator.py)
      |                 structured findings: refs, error type, explanation, values cited (ref + field path)
      v
score.py          match findings to the key by ref -> caught / duplicate / false alarm / hallucinated
      |
experiments.py    many seeds x levels -> results/<run>.json + results/summary.md
      |
app.py            Streamlit demo that replays saved runs (never calls the API)
```

## Run it yourself

```powershell
pip install -r requirements.txt
python -m unittest discover tests -v                          # 31 offline tests, free (a fake Claude)
python plant_errors.py --seed 1 --level hard                  # one batch -> data/hard/seed_001/
python rule_checker.py data/hard/seed_001                     # baseline detector, free
python score.py data/hard/seed_001 rules                      # mark it
python experiments.py --detectors rules --seeds 20            # the free benchmark
streamlit run app.py                                          # the demo
```

Claude runs cost money, so they print an estimate and stop unless you add `--yes`:

```powershell
python experiments.py --detectors rules claude claude_calc --seeds 5 --files 4 --model claude-haiku-5-5
```

Add `--yes` to spend it. `--model` picks the Claude model (default `claude-opus-5-5`) and `--effort` how hard it thinks (default `medium`).

They need Claude API access: `ant auth login` (Claude Console sign-in), or an `ANTHROPIC_API_KEY`. The scripts also pick up a key saved at `~/.fraud-detective/anthropic_api_key.txt` (from my Fraud Detective project) if no key is set.

## Design decisions

* **Real schema, synthetic people.** Field names, units and record shapes follow Terra's published data models (version 2022-03-16), including its rule that a re-sent Daily record replaces the earlier one. No real person's data is used.
* **One consistent world, then errors.** Each user's location, sleep, hourly heart rate and steps are simulated first, and every payload is computed from that. A test checks that 60 clean users pass every check, so any inconsistency a detector reports is either planted or invented.
* **Look-alikes are the real test.** Flagging everything catches every error. Travel, naps, workouts, long runs, Terra updates and rounding measure whether a detector knows what *not* to report.
* **Same knowledge for every detector.** Claude's prompt states the same thresholds the rule checker uses (human heart-rate range, stride range, 60-second rounding), so the comparison is about reasoning, not about who was told more.
* **A controlled comparison.** The two Claude detectors share one prompt and one output schema; the only difference is the calculator tool.
* **Evidence that can be checked.** Findings come back through a strict tool schema with the values relied on, each with a ref and a field path (`heart_rate_data.detailed.hr_samples[3].bpm`). Every cited value is looked up in the export, which turns "hallucinated evidence" into a number.
* **A safe calculator, not code execution.** Expressions are parsed into a syntax tree; only numbers, `+ - * / **` and `round/abs/sum/min/max` are allowed.
* **Agent loop written by hand**, with a turn cap, a single reminder, refusal and cut-off handling, server-side fallbacks, prompt caching and per-call cost accounting.
* **No position leaks.** Users are shuffled after planting; error ids are assigned after sorting.

## Responsible AI

* **Synthetic data only.** Health data is sensitive; every user here is invented.
* **Human in the loop.** The tool proposes findings with refs and evidence a reviewer can check in seconds. It flags data for review; it does not silently delete or change anyone's records.
* **Measure the failure modes, not just accuracy.** False alarms on look-alikes, hallucinated findings and misquoted evidence are reported next to recall: wrongly discarding a real workout or a real trip is a harm too.
* **Least privilege.** Claude gets the export text and a calculator. It cannot read the answer key, run code, browse or touch files; a test checks that no detector's code opens the key.
* **Cost transparency.** Every paid run prints an estimate and needs `--yes`; every result records its token counts and cost.

## Limitations

* **Synthetic and simplified.** Real Terra payloads carry many more fields (HRV, calories, oxygen, stress, hypnograms, device data), minute-level samples and provider quirks. Results here are an upper bound for real data.
* **The rule checker knows the generator.** It was written alongside it, so it catches every planted error by construction. Its one false alarm, a return from travel next to a planted time-zone error, is the realistic part: real data produces combinations nobody wrote a rule for.
* **Haiku 5.5 reached the ceiling.** 100% at both levels means the benchmark is too easy to separate the two Claude detectors or to show where Claude starts to fail. Next: errors that only context reveals (a heart rate that is plausible but impossible for this user, a duplicate split across providers), minute-level samples, longer histories, and more look-alikes per error.
* **Small LLM samples.** Claude runs cost money, so they cover fewer users than the free rule checker; the spread across batches is shown for that reason.
* **One prompt, one effort level.** No prompt tuning was done.
* **Matching by reference.** A finding that describes the right problem but cites the wrong record counts as a miss plus a hallucination.

## Project layout

| File | Role |
|---|---|
| `terra_data.py` | simulated users and Terra Daily / Sleep payloads |
| `plant_errors.py` | errors, look-alikes, shuffling, answer key |
| `rule_checker.py` | detector (a) |
| `claude_detector.py`, `calculator.py` | detectors (b) and (c) |
| `score.py` | scoring (the only reader of the key) |
| `experiments.py` | multi-seed runs and summaries |
| `app.py` | Streamlit demo |
| `tests/test_offline.py` | 31 offline tests with a fake Claude |
| `results/` | saved runs (replayed by the demo) |
