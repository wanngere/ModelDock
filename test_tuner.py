import json
import sqlite3
import tempfile
import unittest
from pathlib import Path


class TestDatasetAndStore(unittest.TestCase):
    def _sample_case(self, cid="dev-001", gid="work-order-031", split="dev",
                     prompt="3号数控机床主轴温度达到85℃，操作员已停机。提取设备、温度和状态，只输出 JSON。"):
        return {
            "id": cid,
            "group_id": gid,
            "source": "manual",
            "split": split,
            "title": "主轴过热并停机",
            "prompt": prompt,
            "rules": {
                "json_valid": True,
                "json_keys": ["设备", "温度", "状态"],
                "must_exclude": ["```"],
            },
            "required_checks": ["json_valid", "must_exclude[0]"],
            "expected": {"设备": "3号数控机床", "温度": 85, "状态": "已停机"},
            "comparison": {
                "mode": "fields",
                "abs_tolerance": {"温度": 0.5},
                "critical_fields": ["温度"],
                "allow_extra": False,
            },
            "rubric": "",
            "critical": True,
        }

    def test_t01_group_split_and_leakage(self):
        import tuner_data as td

        c1 = self._sample_case("c1", "work-order-031", "dev", "工单31原文：主轴过热85度。")
        c2 = self._sample_case("c2", "work-order-031", "test", "工单31改写：主轴温度85度停机。")
        report = td.check_leakage([c1, c2])
        self.assertTrue(any(item["kind"] == "group" for item in report["hard_leaks"]))

        cases = [
            self._sample_case(f"c{i}", f"grp-{i // 2}", "dev", f"设备{i}温度{60 + i}度正常。")
            for i in range(10)
        ]
        split_a, meta_a = td.split_dataset_by_group(cases, seed=42, dev_ratio=0.8)
        split_b, meta_b = td.split_dataset_by_group(cases, seed=42, dev_ratio=0.8)
        self.assertEqual([c["split"] for c in split_a], [c["split"] for c in split_b])
        self.assertEqual(meta_a["test_count"], 2)
        self.assertEqual(meta_a["dev_count"], 8)
        self.assertEqual(td.check_leakage(split_a)["hard_leaks"], [])
        # Single group cannot be split across dev/test
        only_one_group, meta_one = td.split_dataset_by_group([c1, c2], seed=42, dev_ratio=0.8)
        self.assertTrue(all(c["split"] == "dev" for c in only_one_group))
        self.assertEqual(meta_one["test_count"], 0)

    def test_t02_prompt_fewshot_and_near_dup_leakage(self):
        import tuner_data as td

        dev_c = self._sample_case("d1", "g1", "dev", "请翻译下面这段技术说明：系统在主轴温度超过八十五度时自动停机并报警。")
        test_exact = self._sample_case("t1", "g2", "test", "请翻译下面这段技术说明:   系统在主轴温度超过八十五度时自动停机并报警。")
        test_fewshot = self._sample_case("t2", "g3", "test", "提取维修记录中的设备型号与告警代码。")
        test_near = self._sample_case("t3", "g4", "test", "请翻译下面这段技术说明：系统在主轴温度超过八十五度时自动停机且报警。")

        few_shots = [{"user": "提取维修记录中的设备型号与告警代码。", "assistant": "{}"}]
        sys_prompt = "你是助手。示例题：请翻译下面这段技术说明: 系统在主轴温度超过八十五度时自动停机并报警。"
        report = td.check_leakage([dev_c, test_exact, test_fewshot, test_near], sys_prompt, few_shots)
        kinds = {item["kind"] for item in report["hard_leaks"]}
        self.assertIn("few_shot", kinds)
        self.assertIn("system_prompt", kinds)
        self.assertTrue(any(item["test_id"] == "t3" and item["similarity"] >= 0.90 for item in report["near_duplicates"]))

        # Case validation rejects invalid regex, negative tolerance, unresolvable required_checks
        bad = self._sample_case()
        bad["required_checks"] = ["nonexistent_rule"]
        with self.assertRaises(ValueError):
            td.validate_case(bad)
        bad2 = self._sample_case()
        bad2["comparison"]["abs_tolerance"] = {"温度": -1}
        with self.assertRaises(ValueError):
            td.validate_case(bad2)

    def test_t03_exposure_tracking_across_profiles(self):
        import tuner_data as td

        db = sqlite3.connect(":memory:")
        store = td.TunerStore(db)
        store.init_schema()

        test_cases = [
            self._sample_case("t1", "grp-secret-1", "test", "保留测试题一：排查 5 号空压机压力告警。"),
            self._sample_case("t2", "grp-secret-2", "test", "保留测试题二：排查 6 号冷却塔液位低。"),
        ]
        ds1 = td.freeze_dataset("ds-1", 1, test_cases, split_seed=42)
        store.save_dataset(ds1)
        fps1 = td.exposure_fingerprints(ds1)
        self.assertEqual(store.find_exposures(fps1), [])

        store.record_exposures(fps1, run_id="run-001", created_at=1000)
        # Re-imported under a different dataset & profile with new case IDs
        reimported = [
            self._sample_case("new-id-1", "grp-other", "test", "保留测试题一：排查 5 号空压机压力告警。"),
        ]
        ds2 = td.freeze_dataset("ds-2", 1, reimported, split_seed=7)
        hits = store.find_exposures(td.exposure_fingerprints(ds2))
        self.assertTrue(any(h["run_id"] == "run-001" for h in hits))

        # Brand new unseen group & prompt is clean
        fresh = [self._sample_case("f1", "grp-fresh-9", "test", "全新工单：检查 9 号变频器电流波动。")]
        ds3 = td.freeze_dataset("ds-3", 1, fresh, split_seed=7)
        self.assertEqual(store.find_exposures(td.exposure_fingerprints(ds3)), [])
        db.close()

    def test_t13_store_recovery_and_pruning(self):
        import tuner_data as td

        db = sqlite3.connect(":memory:")
        store = td.TunerStore(db)
        self.assertEqual(store.init_schema(), 0)

        prof = td.new_profile("MySQL DBA", template="code", idea="只输出建表 SQL")
        saved = store.save_profile(prof)
        self.assertEqual(saved["version"], 1)
        saved["system_prompt"] += "\n禁止废话"
        saved2 = store.save_profile(saved)
        self.assertEqual(saved2["version"], 2)
        self.assertEqual(saved2["parent_version"], 1)

        # Simulate stale running run recovered on next init_schema
        snap_id = store.save_snapshot({"id": "snap-run-0", "data": "keep"})
        store.save_run({
            "id": "run-stale", "profile_id": saved["id"], "snapshot_id": snap_id,
            "status": "running", "created_at": 100, "pinned": False,
        })
        recovered = store.init_schema()
        self.assertEqual(recovered, 1)
        self.assertEqual(store.get_run("run-stale")["status"], "aborted")

        # Atomic review + run update
        store.append_review_and_update_run(
            {"run_id": "run-stale", "target_id": "c1", "revision": 1, "note": "ok"},
            {**store.get_run("run-stale"), "summary": {"reviewed_count": 1}},
        )
        self.assertEqual(len(store.list_reviews("run-stale")), 1)
        # Simulated write error on duplicate primary key rolls back run update too
        with self.assertRaises(sqlite3.IntegrityError):
            store.append_review_and_update_run(
                {"run_id": "run-stale", "target_id": "c1", "revision": 1, "note": "dup"},
                {**store.get_run("run-stale"), "summary": {"reviewed_count": 999}},
            )
        self.assertEqual(store.get_run("run-stale")["summary"]["reviewed_count"], 1)

        # Retention pruning protects pinned, delivery-linked runs, referenced snapshots, and exposures
        store.record_exposures([("prompt", "abc123")], "run-old-1", 10)
        for i in range(4):
            sid = store.save_snapshot({"id": f"snap-{i}", "idx": i})
            store.save_run({
                "id": f"run-old-{i}", "profile_id": saved["id"], "snapshot_id": sid,
                "status": "completed", "created_at": 200 + i, "pinned": (i == 0),
            })
        store.save_delivery({"id": "del-1", "run_id": "run-old-1", "profile_id": saved["id"], "created_at": 500})

        res = store.prune_runs(per_profile=2, global_limit=3)
        self.assertGreaterEqual(res["deleted"], 1)
        self.assertIsNotNone(store.get_run("run-old-0"))  # pinned
        self.assertIsNotNone(store.get_run("run-old-1"))  # delivery-linked
        self.assertIsNotNone(store.get_snapshot("snap-1"))
        self.assertEqual(len(store.find_exposures([("prompt", "abc123")])), 1)

        # Legacy v1 migration preserves IDs and defaults split to dev
        legacy = {
            "id": "p-old", "name": "旧方案", "version": 3,
            "cases": [{"id": "legacy-1", "title": "旧题", "prompt": "你好", "rules": {}}],
        }
        migrated = store.migrate_legacy_profile(legacy)
        self.assertEqual(migrated["cases"][0]["id"], "legacy-1")
        self.assertEqual(migrated["cases"][0]["split"], "dev")
        db.close()


if __name__ == "__main__":
    unittest.main()
