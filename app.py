"""
app.py - the Wearable Data Auditor demo. It REPLAYS saved runs; it never calls the Claude API.

Run it with:   streamlit run app.py
"""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import experiments
import score
from terra_data import parse_time

ROOT = Path(__file__).parent
RESULTS_DIR = ROOT / "results"
NAMES = {"rules": "Rule checker", "claude": "Claude, reading", "claude_calc": "Claude + calculator"}
# Categorical slots 1-3 of the dataviz reference palette, always in this order.
COLORS = {"Rule checker": "#257de0", "Claude, reading": "#f47230", "Claude + calculator": "#00b894"}
OUTCOME_LABELS = {"caught": "✅ caught a planted error", "duplicate": "➖ repeats a caught error",
                  "lookalike": "⚠️ false alarm on an innocent look-alike", "hallucinated": "👻 matches nothing (hallucinated)"}

st.set_page_config(page_title="Wearable Data Auditor", layout="wide")


def run_files():
    return sorted(p for p in RESULTS_DIR.glob("*.json") if p.name != "summary.json")


@st.cache_data
def load_runs(signature):
    """signature (file names and change times) makes the cache reload when a run is added or updated."""
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in run_files()}


def pct(x):
    return "n/a" if x is None else f"{x * 100:.0f}%"


def local(text):
    """'2026-11-05T23:12:00+05:30' -> 'Nov 05 23:12 (+05:30)'"""
    moment = parse_time(text)
    return f"{moment:%b %d %H:%M} ({text[-6:]})"


def overview(export, entry):
    """One row per record: the numbers a reviewer looks at first, plus what the key says about it."""
    marks = {}
    for e in entry["errors"]:
        for ref in e["refs"]:
            marks.setdefault(ref, []).append(f"🔴 {e['id']} {e['type'].replace('_', ' ')}")
    for la in entry["lookalikes"]:
        for ref in la["refs"]:
            marks.setdefault(ref, []).append(f"🟢 {la['id']} {la['kind'].replace('_', ' ')}")
    rows = []
    for r in export["records"]:
        d, meta = r["data"], r["data"]["metadata"]
        row = {"Ref": r["ref"], "Start": local(meta["start_time"]), "End": local(meta["end_time"])}
        if r["type"] == "daily":
            hr, dist = d["heart_rate_data"]["summary"], d["distance_data"]
            row.update({"Steps": dist["steps"], "Distance (m)": dist["distance_meters"],
                        "Stride (m)": round(dist["distance_meters"] / dist["steps"], 3) if dist["steps"] else None,
                        "HR avg/max/min": f"{hr['avg_hr_bpm']} / {hr['max_hr_bpm']} / {hr['min_hr_bpm']}",
                        "Samples": len(d["heart_rate_data"]["detailed"]["hr_samples"])})
        else:
            sd = d["sleep_durations_data"]
            row.update({"Asleep (min)": sd["asleep"]["duration_asleep_state_seconds"] / 60,
                        "In bed (min)": sd["other"]["duration_in_bed_seconds"] / 60,
                        "Nap": "yes" if meta.get("is_nap") else ""})
        row["Answer key"] = ", ".join(marks.get(r["ref"], []))
        rows.append(row)
    return pd.DataFrame(rows)


st.title("Wearable Data Auditor")
st.caption("Can an AI catch the errors in wearable health data before an app or an AI assistant uses it? "
           "A benchmark on synthetic data in Terra's Unified API format, with planted errors, innocent "
           "look-alikes and a hidden answer key. All users are fictional; this page replays saved runs and "
           "never calls the Claude API.")

runs = load_runs(tuple((p.name, p.stat().st_mtime) for p in run_files()))
if not runs:
    st.info("No saved runs yet. Run `python experiments.py --detectors rules --seeds 20` first.")
    st.stop()

# Runs that include Claude come first: they are the interesting ones.
order = sorted(runs, key=lambda t: (len(runs[t]["meta"]["detectors"]) == 1, t))
tag = st.sidebar.selectbox("Saved run", order)
data = runs[tag]
meta = data["meta"]
st.sidebar.write(f"**Levels:** {', '.join(meta['levels'])}  \n**Batches per level:** {len(meta['seeds'])}  \n"
                 f"**Users per batch:** {meta['files_per_batch']}")
if meta.get("model"):
    st.sidebar.write(f"**Claude model:** {meta['model']}  \n**Effort:** {meta['effort']}")
if meta.get("stopped_early"):
    st.sidebar.warning(f"This run stopped early: {meta['stopped_early']}")

results_tab, explorer_tab, how_tab = st.tabs(["Results", "Data explorer", "How it works"])

# ---------------------------------------------------------------- results
with results_tab:
    rows = experiments.summarize(data["records"])
    st.subheader("Scores (mean ± standard deviation across batches)")
    st.dataframe(pd.DataFrame([{
        "Level": r["level"], "Detector": NAMES[r["detector"]], "Users": r["files"],
        "Recall": experiments.fmt(r["recall_mean"], r["recall_sd"]),
        "Precision": experiments.fmt(r["precision_mean"], r["precision_sd"]),
        "Type correct": pct(r["type_accuracy"]),
        "Look-alike false alarms": experiments.fmt(r["lookalike_false_alarm_rate_mean"], r["lookalike_false_alarm_rate_sd"]),
        "Hallucinated per user": f"{r['hallucinated_per_file']:.2f}",
        "Misquoted values": pct(r["misquote_rate"]),
        "Cost per user": f"${r['cost_per_file']:.4f}",
    } for r in rows]), hide_index=True, width="stretch")

    measure = st.radio("Chart", ["Recall", "Precision", "Look-alike false alarms"], horizontal=True)
    key = {"Recall": "recall", "Precision": "precision", "Look-alike false alarms": "lookalike_false_alarm_rate"}[measure]
    chart_data = pd.DataFrame([{"Level": r["level"], "Detector": NAMES[r["detector"]],
                                "Value": (r[key + "_mean"] or 0) * 100,
                                "Spread": "" if r[key + "_sd"] is None else f"± {r[key + '_sd'] * 100:.0f}"}
                               for r in rows])
    present = [n for n in COLORS if n in set(chart_data["Detector"])]
    chart = alt.Chart(chart_data).mark_bar(cornerRadiusEnd=4, size=26).encode(
        x=alt.X("Detector:N", sort=present, title=None, axis=alt.Axis(labels=False, ticks=False)),
        y=alt.Y("Value:Q", title=f"{measure} (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Detector:N", sort=present, legend=alt.Legend(orient="top", title=None),
                        scale=alt.Scale(domain=present, range=[COLORS[n] for n in present])),
        column=alt.Column("Level:N", title=None, sort=["easy", "hard"]),
        tooltip=["Level", "Detector", alt.Tooltip("Value:Q", format=".0f", title=f"{measure} %"), "Spread"],
    ).properties(width=220, height=260)
    st.altair_chart(chart)

    st.subheader("Catch rate by error type")
    st.dataframe(pd.DataFrame([{
        "Level": r["level"], "Detector": NAMES[r["detector"]],
        **{t.replace("_", " "): (f"{round((r['recall_by_type'].get(t) or 0) * r['planted_by_type'][t])}"
                                 f"/{r['planted_by_type'][t]}" if r["planted_by_type"].get(t) else "-")
           for t in score.ERROR_TYPES},
    } for r in rows]), hide_index=True, width="stretch")

# ---------------------------------------------------------------- explorer
with explorer_tab:
    c1, c2, c3 = st.columns(3)
    level = c1.selectbox("Level", meta["levels"])
    seed = c2.selectbox("Batch (seed)", meta["seeds"])
    names = sorted({r["file"] for r in data["records"] if r["level"] == level and r["seed"] == seed})
    name = c3.selectbox("User", names)
    text = data["files"].get(f"{level}/{seed}/{name}", "")
    entry = data["keys"][f"{level}/{seed}"]["files"][name]
    export = json.loads(text)

    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**{name}**: {export['user']['provider']} user, {len(export['records'])} records in the order "
                    f"the webhooks arrived. The *Answer key* column is hidden from every detector.")
        table = overview(export, entry)
        st.markdown("Daily records")
        st.dataframe(table[table["Ref"].str.startswith("D")].dropna(axis=1, how="all"), hide_index=True, width="stretch")
        st.markdown("Sleep records")
        st.dataframe(table[table["Ref"].str.startswith("S")].dropna(axis=1, how="all"), hide_index=True, width="stretch")
        ref = st.selectbox("Show one record's Terra payload", [r["ref"] for r in export["records"]])
        st.json(next(r for r in export["records"] if r["ref"] == ref)["data"], expanded=False)
    with right:
        st.markdown("**Answer key** (hidden from every detector)")
        for e in entry["errors"]:
            st.markdown(f"- 🔴 **{e['id']} {e['type'].replace('_', ' ')}** ({', '.join(e['refs'])}): {e['description']}")
        for la in entry["lookalikes"]:
            st.markdown(f"- 🟢 **{la['id']} look-alike: {la['kind'].replace('_', ' ')}** ({', '.join(la['refs'])}): "
                        f"{la['description']}")
        if not entry["errors"] and not entry["lookalikes"]:
            st.markdown("- A clean export: nothing planted.")
        for det in meta["detectors"]:
            record = next((r for r in data["records"] if r["level"] == level and r["seed"] == seed
                           and r["file"] == name and r["detector"] == det), None)
            if not record:
                continue
            result, s = record["result"], record["score"]
            st.markdown(f"---\n**{NAMES[det]}**: caught {s['n_caught']} of {s['n_errors']}, "
                        f"{s['n_findings']} finding(s), ${result.get('cost_usd', 0):.4f}")
            if result.get("error"):
                st.warning(result["error"])
            for f, o in zip(result["findings"], s["outcomes"]):
                st.markdown(f"- {OUTCOME_LABELS[o['outcome']]}: *{f['error_type'].replace('_', ' ')}* "
                            f"({', '.join(f['refs'])}) {f['explanation']}")
                if o["misquoted"]:
                    st.caption(f"   Misquoted values (not in the export at that ref): {o['misquoted']}")
            for miss in s["missed"]:
                st.markdown(f"- ❌ missed {miss}")
            if result.get("steps"):
                with st.expander(f"How {NAMES[det]} worked ({result.get('turns', 0)} turn(s))"):
                    for step in result["steps"]:
                        st.markdown(f"**{step['kind']}**")
                        st.text(step["text"])

# ---------------------------------------------------------------- how it works
with how_tab:
    st.markdown("""
**Why this matters.** Health apps and AI assistants increasingly read wearable data through one API. If
that data has a unit mix-up, a shifted time zone or a night of sleep counted twice, every chart, score
and piece of AI advice built on it is wrong, confidently.

**The benchmark**

1. `terra_data.py` simulates ten days of one fictional user (where they are, when they sleep, their heart
   rate each hour, their steps) and writes Terra Unified API **Daily** and **Sleep** payloads from it, in
   the order the webhooks would arrive. Clean data passes every consistency check exactly.
2. `plant_errors.py` hides six kinds of data-quality errors (impossible heart-rate readings, summaries that
   disagree with their samples, distances in km or feet, sleep durations that don't add up, a day stamped
   with the wrong UTC offset, the same night delivered twice) **and** innocent look-alikes (real travel, a nap,
   a hard workout, a long run, Terra re-sending a Daily record with updated values, rounding).
3. Three detectors read only the export:
   - **Rule checker**: hand-written thresholds and consistency checks. No AI.
   - **Claude, reading**: Claude audits the export on its own.
   - **Claude + calculator**: the same prompt plus a safe calculator tool, nothing else changed.
4. `score.py` (the only file that reads the answer key) measures recall, precision, false alarms on
   look-alikes, hallucinated findings, misquoted evidence values and cost.

**Levels:** easy errors are big (a 280 bpm reading, a 15-30 bpm summary gap, km instead of meters, a 5-hour
offset error, an exact duplicate); hard errors are small or need context (a 160 bpm reading in the middle
of the night, a 3-6 bpm summary gap, feet instead of meters, a one-hour offset error, a re-processed
duplicate a few minutes off), with up to two errors and three look-alikes per user.
""")
