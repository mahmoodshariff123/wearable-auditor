"""
Offline tests: check the whole benchmark works WITHOUT calling the Claude API.

A FakeClaude plays back replies written by hand, in the same shape as the
real API. So the agent loop, the calculator, the scorer and the demo are
all tested for free.

Run with:   python -m unittest discover tests -v
"""

import json
import random
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import calculator                      # noqa: E402
import claude_detector                 # noqa: E402
import experiments                     # noqa: E402
import plant_errors                    # noqa: E402
import rule_checker                    # noqa: E402
import score                           # noqa: E402
import terra_data as td                # noqa: E402


# ---- replies shaped like the real API's ------------------------------------------

def usage(i=1000, o=200):
    return SimpleNamespace(input_tokens=i, output_tokens=o, cache_creation_input_tokens=0, cache_read_input_tokens=0)


def reply(*blocks, stop_reason="tool_use"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason, usage=usage(), model="claude-opus-5-5")


def thinking(text):
    return SimpleNamespace(type="thinking", thinking=text)


def tool(call_id, name, **tool_input):
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=tool_input)


FINDING = {"refs": ["D-04"], "error_type": "units_mixup", "explanation": "6.84 m over 9120 steps.",
           "values_cited": [{"ref": "D-04", "field": "distance_data.distance_meters", "value": "6.84"}]}


class FakeClaude:
    """Stands in for anthropic.Anthropic(). Plays back scripted replies and keeps every request."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        return self.replies.pop(0)


def quiet(_line):
    pass


def clean_text(seed):
    return td.render(td.clean_export(seed))


# ---- the data ---------------------------------------------------------------------

class TestTerraData(unittest.TestCase):
    def test_clean_exports_pass_every_check(self):
        for seed in range(60):
            self.assertEqual(rule_checker.detect(clean_text(seed))["findings"], [], seed)

    def test_payloads_use_terra_field_names(self):
        export = td.clean_export(3)
        daily = next(r for r in export["records"] if r["type"] == "daily")["data"]
        sleep = next(r for r in export["records"] if r["type"] == "sleep")["data"]
        self.assertEqual(set(daily), {"metadata", "heart_rate_data", "distance_data", "device_data"})
        self.assertEqual(set(daily["heart_rate_data"]["summary"]),
                         {"avg_hr_bpm", "max_hr_bpm", "min_hr_bpm", "resting_hr_bpm"})
        self.assertEqual(set(daily["heart_rate_data"]["detailed"]["hr_samples"][0]), {"timestamp", "bpm"})
        self.assertEqual(set(sleep["sleep_durations_data"]["asleep"]),
                         {"duration_asleep_state_seconds", "duration_deep_sleep_state_seconds",
                          "duration_light_sleep_state_seconds", "duration_REM_sleep_state_seconds"})
        self.assertIn("summary_id", sleep["metadata"])
        self.assertIn("is_nap", sleep["metadata"])

    def test_export_is_valid_json_with_unique_refs_in_arrival_order(self):
        export = json.loads(clean_text(5))
        refs = [r["ref"] for r in export["records"]]
        self.assertEqual(len(refs), len(set(refs)))
        dailies = [r for r in refs if r.startswith("D-")]
        self.assertEqual(dailies, [f"D-{i:02d}" for i in range(1, len(dailies) + 1)])

    def test_same_seed_same_batch_and_different_seeds_differ(self):
        a, b = plant_errors.build_batch(4, "hard"), plant_errors.build_batch(4, "hard")
        self.assertEqual(a, b)
        self.assertNotEqual(a["files"], plant_errors.build_batch(5, "hard")["files"])

    def test_planted_files_are_not_found_by_position(self):
        positions = set()
        for seed in range(1, 11):
            key = plant_errors.build_batch(seed, "easy")["key"]
            positions.add(tuple(name for name, f in key["files"].items() if f["errors"]))
        self.assertGreater(len(positions), 3)

    def test_exports_do_not_leak_the_key(self):
        for text in plant_errors.build_batch(1, "hard")["files"].values():
            for word in ("planted", "answer", "look-alike", "lookalike", "glitch", "copy", "E01", "L01"):
                self.assertNotIn(word, text)


class TestPlanting(unittest.TestCase):
    def test_every_error_is_in_the_export_and_apart_from_the_lookalikes(self):
        for level in plant_errors.LEVELS:
            for seed in range(1, 9):
                batch = plant_errors.build_batch(seed, level)
                for name, text in batch["files"].items():
                    entry, refs = batch["key"]["files"][name], {r["ref"] for r in json.loads(text)["records"]}
                    error_refs = {ref for e in entry["errors"] for ref in e["refs"]}
                    look_refs = {ref for la in entry["lookalikes"] for ref in la["refs"]}
                    self.assertTrue(error_refs <= refs and look_refs <= refs, f"{level} {seed} {name}")
                    self.assertFalse(error_refs & look_refs, f"{level} {seed} {name}")
                    types = [e["type"] for e in entry["errors"]]
                    self.assertEqual(len(types), len(set(types)))

    def test_lookalikes_alone_break_no_check(self):
        for level in plant_errors.LEVELS:
            for seed in range(1, 9):
                batch = plant_errors.build_batch(seed, level)
                for name, text in batch["files"].items():
                    if not batch["key"]["files"][name]["errors"]:
                        self.assertEqual(rule_checker.detect(text)["findings"], [], f"{level} {seed} {name}")

    def test_error_counts_per_level(self):
        easy = plant_errors.build_batch(2, "easy")["key"]["files"].values()
        hard = plant_errors.build_batch(2, "hard")["key"]["files"].values()
        self.assertEqual(sum(len(f["errors"]) for f in easy), 5)
        self.assertEqual(sum(len(f["errors"]) for f in hard), 8)
        self.assertTrue(all(len(f["errors"]) <= 1 for f in easy))
        self.assertTrue(all(len(f["errors"]) <= 2 for f in hard))

    def test_every_error_type_and_lookalike_kind_gets_planted(self):
        types, kinds = set(), set()
        for level in plant_errors.LEVELS:
            for seed in range(1, 6):
                for f in plant_errors.build_batch(seed, level)["key"]["files"].values():
                    types |= {e["type"] for e in f["errors"]}
                    kinds |= {la["kind"] for la in f["lookalikes"]}
        self.assertEqual(types, set(plant_errors.ERROR_TYPES))
        self.assertEqual(kinds, set(plant_errors.LOOKALIKE_KINDS))


# ---- the detectors ----------------------------------------------------------------

class TestRuleChecker(unittest.TestCase):
    def test_catches_every_error_without_false_alarms(self):
        for level in plant_errors.LEVELS:
            for seed in range(1, 6):
                batch = plant_errors.build_batch(seed, level)
                for name, text in batch["files"].items():
                    s = score.score_file(rule_checker.detect(text)["findings"], batch["key"]["files"][name], text)
                    self.assertEqual(s["n_caught"], s["n_errors"], f"{level} {seed} {name}")
                    self.assertEqual(s["n_hallucinated"] + s["n_lookalike_alarms"], 0, f"{level} {seed} {name}")
                    self.assertEqual(s["values_misquoted"], 0, f"{level} {seed} {name}")


class TestCalculator(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(calculator.evaluate("sum([62, 64, 61]) / 3"), 62.333333)
        self.assertEqual(calculator.evaluate("round(6840.5 / 9120, 3)"), 0.75)

    def test_refuses_anything_that_is_not_arithmetic(self):
        for bad in ["__import__('os').system('dir')", "open('x')", "(1).real", "x + 1", "'a' * 3",
                    "9 ** 99", "1 / 0", "[1, 2]", "lambda: 1"]:
            with self.assertRaises(calculator.CalcError, msg=bad):
                calculator.evaluate(bad)

    def test_run_reports_each_result_and_errors(self):
        text, is_error = calculator.run(["1 + 2", "nonsense"])
        self.assertIn("1. 1 + 2 = 3", text)
        self.assertIn("2. nonsense -> error", text)
        self.assertFalse(is_error)
        self.assertTrue(calculator.run([])[1])


class TestClaudeDetector(unittest.TestCase):
    EXPORT = clean_text(1)

    def test_reader_submits_in_one_turn(self):
        fake = FakeClaude([reply(thinking("Checking strides."), tool("t1", "submit_findings", findings=[FINDING]))])
        result = claude_detector.review(self.EXPORT, fake, calculator_on=False, log=quiet)
        self.assertIsNone(result["error"])
        self.assertEqual(result["findings"][0]["refs"], ["D-04"])
        self.assertEqual(result["turns"], 1)
        request = fake.requests[0]
        self.assertEqual([t["name"] for t in request["tools"]], ["submit_findings"])
        self.assertEqual(request["output_config"], {"effort": claude_detector.EFFORT})
        self.assertEqual(request["thinking"]["type"], "adaptive")
        self.assertEqual(request["fallbacks"], "default")
        self.assertNotIn("calculate", request["system"])
        self.assertIn("<export>", request["messages"][0]["content"])

    def test_calculator_loop_sends_results_back(self):
        fake = FakeClaude([
            reply(tool("c1", "calculate", expressions=["6840.5 / 9120", "2 +"])),
            reply(tool("s1", "submit_findings", findings=[])),
        ])
        result = claude_detector.review(self.EXPORT, fake, calculator_on=True, log=quiet)
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["turns"], 2)
        tool_result = fake.requests[1]["messages"][-1]["content"][0]
        self.assertEqual(tool_result["tool_use_id"], "c1")
        self.assertIn("= 0.75005", tool_result["content"])
        self.assertIn("error", tool_result["content"])
        self.assertFalse(tool_result["is_error"])
        self.assertIn("cache_control", fake.requests[0])

    def test_calculator_is_refused_when_switched_off(self):
        fake = FakeClaude([reply(tool("c1", "calculate", expressions=["1+1"])),
                           reply(tool("s1", "submit_findings", findings=[]))])
        claude_detector.review(self.EXPORT, fake, calculator_on=False, log=quiet)
        self.assertTrue(fake.requests[1]["messages"][-1]["content"][0]["is_error"])

    def test_reminds_once_then_gives_up(self):
        words = SimpleNamespace(type="text", text="Looks fine to me.")
        fake = FakeClaude([reply(words, stop_reason="end_turn"), reply(words, stop_reason="end_turn")])
        result = claude_detector.review(self.EXPORT, fake, log=quiet)
        self.assertIn("without submitting", result["error"])
        self.assertEqual(fake.requests[1]["messages"][-1]["content"], "Please finish by calling submit_findings.")

    def test_refusal_and_cut_off_stop_safely(self):
        for stop, message in (("refusal", "declined"), ("max_tokens", "cut off")):
            result = claude_detector.review(self.EXPORT, FakeClaude([reply(stop_reason=stop)]), log=quiet)
            self.assertIn(message, result["error"])
            self.assertEqual(result["findings"], [])

    def test_models_without_fallbacks_get_none(self):
        fake = FakeClaude([reply(tool("s1", "submit_findings", findings=[]))])
        claude_detector.review(self.EXPORT, fake, model="claude-haiku-5-5", log=quiet)
        self.assertNotIn("fallbacks", fake.requests[0])

    def test_malformed_findings_are_cleaned(self):
        raw = {"findings": [{"refs": ["d-04 "], "error_type": "made_up", "explanation": "x",
                             "values_cited": [{"ref": "d-04", "field": " distance_data.steps", "value": 9120},
                                              {"ref": "D-04", "value": None}]}, "junk"]}
        self.assertEqual(claude_detector.clean_findings(raw), [{
            "refs": ["D-04"], "error_type": "other", "explanation": "x",
            "values_cited": [{"ref": "D-04", "field": "distance_data.steps", "value": "9120"}]}])

    def test_cost(self):
        totals = {"input": 1_000_000, "output": 100_000, "cache_write": 0, "cache_read": 1_000_000}
        self.assertAlmostEqual(claude_detector.cost_usd(totals, "claude-opus-5-5"), 4.0 + 2.0 + 0.2)


class TestDetectorsNeverSeeTheKey(unittest.TestCase):
    def test_detector_code_does_not_open_the_key(self):
        for name in ("rule_checker.py", "claude_detector.py", "calculator.py", "terra_data.py"):
            self.assertNotIn("answer_key", (ROOT / name).read_text(encoding="utf-8"), name)

    def test_load_files_reads_only_the_files_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            plant_errors.write_batch(plant_errors.build_batch(1, "easy", 3), tmp)
            self.assertEqual(sorted(plant_errors.load_files(tmp)), ["U01", "U02", "U03"])
            self.assertTrue((Path(tmp) / "key" / "answer_key.json").exists())

    def test_a_smaller_batch_leaves_no_old_files_behind(self):
        with tempfile.TemporaryDirectory() as tmp:
            plant_errors.write_batch(plant_errors.build_batch(1, "easy", 6), tmp)
            (Path(tmp) / "findings_claude.json").write_text("{}", encoding="utf-8")
            plant_errors.write_batch(plant_errors.build_batch(1, "easy", 4), tmp)
            self.assertEqual(sorted(plant_errors.load_files(tmp)), ["U01", "U02", "U03", "U04"])
            self.assertFalse((Path(tmp) / "findings_claude.json").exists())


# ---- scoring ----------------------------------------------------------------------

class TestScore(unittest.TestCase):
    TEXT = json.dumps({"user": {}, "records": [
        {"ref": "D-01", "type": "daily", "data": {
            "metadata": {"start_time": "2026-11-05T00:00:00+00:00"},
            "heart_rate_data": {"summary": {"max_hr_bpm": 140}, "detailed": {"hr_samples": [{"bpm": 61}, {"bpm": 120}]}},
            "distance_data": {"steps": 9120, "distance_meters": 6.84}}},
        {"ref": "S-01", "type": "sleep", "data": {"metadata": {"is_nap": False, "summary_id": "abc"}}},
        {"ref": "S-02", "type": "sleep", "data": {"metadata": {"is_nap": True}}},
    ]})
    KEY = {"errors": [{"id": "E01", "type": "units_mixup", "refs": ["D-01"]},
                      {"id": "E02", "type": "duplicate_record", "refs": ["S-01", "S-03"]}],
           "lookalikes": [{"id": "L01", "kind": "nap", "refs": ["S-02"]}]}

    def f(self, refs, kind="units_mixup", cited=()):
        return {"refs": refs, "error_type": kind, "explanation": "",
                "values_cited": [{"ref": r, "field": fl, "value": v} for r, fl, v in cited]}

    def test_outcomes(self):
        findings = [self.f(["D-01"], cited=[("D-01", "distance_data.distance_meters", "6.84"),
                                            ("D-01", "distance_data.steps", "9200")]),
                    self.f(["D-01"], "other"),
                    self.f(["S-02"], "duplicate_record"),
                    self.f(["D-09"], "other", cited=[("D-09", "distance_data.steps", "1")])]
        s = score.score_file(findings, self.KEY, self.TEXT)
        self.assertEqual([o["outcome"] for o in s["outcomes"]], ["caught", "duplicate", "lookalike", "hallucinated"])
        self.assertEqual((s["n_caught"], s["n_type_correct"], s["n_correct"]), (1, 1, 2))
        self.assertEqual(s["missed"], ["E02"])
        self.assertEqual((s["values_cited"], s["values_misquoted"]), (3, 2))
        self.assertEqual(s["n_lookalikes_flagged"], 1)

    def test_value_lookup(self):
        records = {r["ref"]: r for r in json.loads(self.TEXT)["records"]}
        check = score.value_in_export
        self.assertTrue(check("D-01", "heart_rate_data.detailed.hr_samples[1].bpm", "120", records))
        self.assertTrue(check("d-01", "data.heart_rate_data.summary.max_hr_bpm", "140", records))
        self.assertTrue(check("D-01", "metadata.start_time", "2026-11-05T00:00:00+00:00", records))
        self.assertTrue(check("D-01", "wrong.path", "61", records))           # found elsewhere in the record
        self.assertTrue(check("S-01", "metadata.is_nap", "false", records))
        self.assertFalse(check("D-01", "heart_rate_data.summary.max_hr_bpm", "150", records))
        self.assertFalse(check("D-01", "metadata.start_time", "2026-11-05T00:00:00+05:30", records))
        self.assertFalse(check("D-07", "distance_data.steps", "9120", records))

    def test_aggregate(self):
        caught = {"result": {"cost_usd": 0.1}, "score": score.score_file([self.f(["D-01"])], self.KEY, self.TEXT)}
        clean = {"result": {"cost_usd": 0.3},
                 "score": score.score_file([self.f(["D-01"])], {"errors": [], "lookalikes": []}, self.TEXT)}
        m = score.aggregate([caught, clean])
        self.assertEqual((m["recall"], m["precision"], m["clean_file_alarm_rate"]), (0.5, 0.5, 1.0))
        self.assertAlmostEqual(m["cost_per_file"], 0.2)


# ---- the whole pipeline -----------------------------------------------------------

class TestExperiments(unittest.TestCase):
    def test_free_and_fake_paid_runs_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fake_replies = [reply(tool(f"s{i}", "submit_findings", findings=[])) for i in range(20)]
            with mock.patch.object(experiments, "RESULTS_DIR", tmp / "results"), \
                    mock.patch.object(experiments, "batch_dir", lambda level, seed: tmp / "data" / level / str(seed)), \
                    mock.patch.object(claude_detector, "make_client", lambda: FakeClaude(fake_replies)):
                args = Namespace(detectors=["rules", "claude"], levels=["easy"], seeds=2, first_seed=1, files=3,
                                 model="claude-opus-5-5", effort="medium", tag="test", yes=True, workers=3)
                experiments.run(args)
                data = json.loads((tmp / "results" / "test.json").read_text(encoding="utf-8"))
                self.assertEqual(len(data["records"]), 12)
                order = [(r["seed"], r["file"], r["detector"]) for r in data["records"]]
                self.assertEqual(order, sorted(order, key=lambda o: (o[0], o[1], o[2] != "rules")))
                summary = (tmp / "results" / "summary.md").read_text(encoding="utf-8")
                self.assertIn("| easy | rules |", summary)
                self.assertIn("| easy | claude |", summary)

    def test_paid_run_needs_yes(self):
        with mock.patch.object(claude_detector, "make_client", side_effect=AssertionError("must not connect")):
            args = Namespace(detectors=["claude"], levels=["easy"], seeds=1, first_seed=1, files=2,
                             model="claude-opus-5-5", effort="medium", tag="never", yes=False)
            experiments.run(args)


class TestDemo(unittest.TestCase):
    def test_app_runs_without_errors_and_without_the_api(self):
        from streamlit.testing.v1 import AppTest
        with mock.patch.dict(sys.modules, {"anthropic": None}):   # importing it would fail
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
        self.assertFalse(app.exception, app.exception)


if __name__ == "__main__":
    unittest.main()
