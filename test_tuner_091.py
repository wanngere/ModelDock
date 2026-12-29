import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tuner_data as data
import tuner_engine as engine
import tuner_score as score


def question(i, group=None, split="dev"):
    return dict(id=str(i), group_id=group or str(i), split=split, prompt=f"题目{i}",
                comparison={"mode": "exact"}, expected="ok")


class StabilityTests(unittest.TestCase):
    def test_duplicate_across_splits_and_blank(self):
        cases = [question(1), question(" 1 ", split="test")]
        with self.assertRaisesRegex(ValueError, "重复"):
            data.freeze_dataset("d", 1, cases)
        with self.assertRaisesRegex(ValueError, "重复"):
            engine.build_plan(data.new_profile(), {"cases": cases})
        with self.assertRaises(ValueError):
            data.freeze_dataset("d", 1, [question(" ")])

    def test_old_snapshot_duplicate(self):
        with self.assertRaises(ValueError):
            score.summarize_run({"cases": [question(1), question(1)]}, [], [])

    def test_group_normalization(self):
        cases = [question(1, "Ｌ１"), question(2, "L1", "test")]
        self.assertEqual(data.check_leakage(cases)["hard_leaks"][0]["kind"], "group")
        self.assertEqual(data.split_dataset_by_group(cases)[1]["group_count"], 1)

    def test_short_prompt_warning(self):
        report = data.check_leakage([question(1, split="test")], "请回答题目1")
        self.assertEqual(report["short_matches"], ["1"])
        self.assertFalse(report["hard_leaks"])

    def test_fast_path_keeps_exact_matches(self):
        cases = [question(1), dict(question(2, split="test"), prompt="题目1")]
        with patch("tuner_data.difflib.SequenceMatcher", side_effect=AssertionError):
            report = data.check_leakage(cases, include_near=False)
        self.assertEqual(report["hard_leaks"][0]["kind"], "prompt")

    def test_overflow_and_nested_nonfinite(self):
        for raw in ('{"a":[1e400]}', '-1e400', 'NaN', '[' * 2000 + ']' * 2000):
            self.assertTrue(score.parse_strict_json(raw)[1])
        self.assertEqual(score.parse_strict_json("1e300"), (1e300, ""))

    def test_big_integer(self):
        for expected in (1, 1.0):
            case = dict(comparison={"mode": "fields"}, expected={"n": expected})
            result = score.score_content('{"n":' + "9" * 400 + '}', case)
            self.assertFalse(result["content_pass"])

    def test_scoring_error_isolated_in_run(self):
        profile = data.new_profile()
        ds = data.freeze_dataset("ds", 1, [question(1), question(2)])
        plan = engine.build_plan(profile, ds)
        reply = dict(text="ok", thinking="", finish_reason="stop", truncated=False,
                     error="", seconds=1, request={}, param_evidence={})
        original = score.score_content

        def faulty(text, case):
            if case["id"] == "1":
                raise OverflowError("test")
            return original(text, case)

        with patch.object(engine, "check_local_model"), patch.object(engine, "chat_once", return_value=reply), \
                patch.object(score, "score_content", side_effect=faulty):
            result = engine.run_experiment(plan, {}, {})
        self.assertEqual(result["status"], "completed")
        self.assertTrue(any("评分失败" in o["error"] for o in result["observations"]))
        self.assertTrue(any(o["case_id"] == "2" and o["task_pass"] for o in result["observations"]))

    def test_corrupt_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            for raw in (b"[]", b"null", b"\xff", b'{"files":{"a":42}}'):
                Path(folder, "a").touch()
                Path(folder, "manifest.json").write_bytes(raw)
                ok, errors = engine.verify_bundle_manifest(folder)
                self.assertFalse(ok)
                self.assertTrue(errors)

    def test_weak_vs_consistent_improvement(self):
        cases = [question(i, split="test") for i in range(100)]
        plan = dict(cases=cases, purpose="independent_test", arms=["A", "D"])
        for gains, code in [(1, "insufficient_evidence"), (100, "improved")]:
            obs = [dict(case_id=str(i), arm_id=arm, repeat_index=0, status="done",
                        task_pass=arm == "D" and i < gains, seconds=1)
                   for i in range(100) for arm in plan["arms"]]
            summary = score.summarize_run(plan, obs, [])
            self.assertEqual(summary["verdict"]["code"], code)
            self.assertEqual(summary["pairs"]["A_vs_D"]["delta_ci95_pp"][0],
                             0 if gains == 1 else 100)

    def test_empty_string_id_rejected_consistently(self):
        with self.assertRaisesRegex(ValueError, "重复|为空"):
            data.freeze_dataset("d", 1, [question("")])
        with self.assertRaisesRegex(ValueError, "重复|为空"):
            data.split_dataset_by_group([question("")])

    def test_awaiting_review_completed_enforces_bootstrap_ci(self):
        cases = [
            dict(id=str(i), group_id=str(i), split="test", prompt=f"写作题{i}",
                 rules={}, comparison={"mode": "rubric"}, rubric="表达清晰")
            for i in range(100)
        ]
        plan = dict(cases=cases, purpose="independent_test", arms=["A", "D"],
                    repeat_count=1, scoring_policy={"rubric_source": "human", "rubric_pass_line": 80})
        obs = [dict(case_id=str(i), arm_id=arm, repeat_index=0, status="done",
                    text="正文", error="", truncated=False, hard_pass=True, seconds=1)
               for i in range(100) for arm in ("A", "D")]
        # Only 1 of 100 groups improved (A=50, D=90 on i==0; rest both fail at 50)
        reviews = [
            dict(run_id="r", target_id=f"{i}:0", case_id=str(i), repeat_index=0, revision=1,
                 status="reviewed", scores={"A": 50.0, "D": 90.0 if i == 0 else 50.0},
                 winner="D" if i == 0 else "tie", source="human")
            for i in range(100)
        ]
        # Even when called while run_status is still "awaiting_review" (transitioning to completed),
        # the 95% Bootstrap CI gate MUST still run and reject weak +1pp improvement.
        summary = score.summarize_run(plan, obs, reviews, run_status="awaiting_review")
        self.assertIsNotNone(summary["pairs"]["A_vs_D"].get("delta_ci95_pp"))
        self.assertEqual(summary["verdict"]["code"], "insufficient_evidence")

    def test_independent_test_leakage_does_not_freeze_polluted_dataset(self):
        import gc
        import os
        from app import Dock
        from engines import Model, OLLAMA
        from metrics import History

        if not (os.getenv("DISPLAY") or os.name == "nt"):
            self.skipTest("requires display")
        self.addCleanup(gc.collect)
        with patch("dashboard.metrics.History", side_effect=lambda: History(":memory:")), \
                patch("core.gpu", return_value=[]), \
                patch("workbench.discover", return_value=([], [])):
            app = Dock()
        self.addCleanup(app.close)
        app.page(10)
        app.update()
        row = Model(OLLAMA, 11434, "qwen:7b", "loaded")
        app._tuner_fill_models(([row], ["Ollama · 1 项"]))
        app.tuner_cases = [
            data.validate_case(question(1, group="same-g", split="dev")),
            data.validate_case(question(2, group="same-g", split="test")),
        ]
        app.tuner_dirty = False
        app.tuner_mode_box.set("独立测试（保留集）")
        before_ds = app.tuner_store.latest_dataset(app.tuner_profile["dataset_id"])
        before_ver = app.tuner_profile["version"]
        app.tuner_start_eval()
        after_ds = app.tuner_store.latest_dataset(app.tuner_profile["dataset_id"])
        self.assertEqual(after_ds, before_ds)
        self.assertEqual(app.tuner_store.get_profile(app.tuner_profile["id"])["version"], before_ver)
        self.assertIn("泄漏", app.tuner_status.get())
