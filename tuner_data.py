"""Domain tuner data schemas, dataset split/leakage/freezing, and SQLite store.

All TunerStore methods are pure synchronous SQLite operations intended to be
invoked exclusively from the Tk main thread (or single-threaded tests).
"""
from collections import defaultdict
from copy import deepcopy
import difflib
import hashlib
import json
import math
import random
import re
import sqlite3
import time
import unicodedata
import uuid

SCHEMA_VERSION = 2

DEFAULT_PARAMS = {
    "temperature": 0.3,
    "top_p": 0.9,
    "repeat_penalty": 1.1,
    "num_ctx": 4096,
    "max_tokens": 512,
    "seed": 42,
}

TEMPLATES = {
    "code": {
        "label": "代码与工程专家",
        "idea": "输出简洁、可直接运行的工程代码与关键原因，避免冗长客套与无依据猜测。",
        "system_prompt": (
            "你是一名严谨的软件工程师。直接给出准确、可运行的代码或修复方案，"
            "说明关键边界与复杂度，不要输出寒暄、道歉或无关铺垫。"
        ),
        "few_shots": [
            {
                "user": "写一个 Python 函数安全读取 JSON 文件，文件不存在时返回空字典。",
                "assistant": (
                    "```python\n"
                    "import json\nfrom pathlib import Path\n\n"
                    "def load_json(path: str) -> dict:\n"
                    "    p = Path(path)\n"
                    "    return json.loads(p.read_text(encoding='utf-8')) if p.is_file() else {}\n"
                    "```"
                ),
            }
        ],
        "params": {**DEFAULT_PARAMS, "temperature": 0.2, "top_p": 0.9},
        "cases": [
            {
                "id": "tpl-code-1",
                "group_id": "tpl-code-g1",
                "source": "template",
                "split": "dev",
                "title": "SQL 建表与索引",
                "prompt": "写一段 MySQL 8 建表语句，保存设备告警记录（id、device_id、level、created_at），并按 device_id 和 created_at 建联合索引。",
                "rules": {
                    "must_include": ["CREATE TABLE", "INDEX", "device_id", "created_at"],
                    "must_exclude": ["希望这对你有帮助", "作为AI"],
                    "regex": "",
                    "json_valid": False,
                    "json_keys": [],
                    "max_chars": 900,
                },
                "required_checks": ["must_include[0]", "must_include[1]"],
                "expected": None,
                "comparison": {"mode": "rules_only", "abs_tolerance": {}, "critical_fields": [], "allow_extra": True},
                "rubric": "SQL 语法适用于 MySQL 8，字段类型合理，联合索引顺序正确，无多余废话。",
                "critical": True,
            }
        ],
    },
    "translate": {
        "label": "技术文档与专业翻译",
        "idea": "准确翻译中英文技术资料，保留专有名词、代码标识符和数字，行文自然专业。",
        "system_prompt": (
            "你是专业技术译者。准确忠实翻译原文，保留所有数字、API 名称、命令行参数与专有名词，"
            "译文自然流畅，不擅自增删事实，只输出译文正文。"
        ),
        "few_shots": [
            {
                "user": "Translate to Chinese: Set `--ctx-size 8192` before starting `llama-server`.",
                "assistant": "启动 `llama-server` 前请设置 `--ctx-size 8192`。",
            }
        ],
        "params": {**DEFAULT_PARAMS, "temperature": 0.25, "top_p": 0.9},
        "cases": [
            {
                "id": "tpl-tr-1",
                "group_id": "tpl-tr-g1",
                "source": "template",
                "split": "dev",
                "title": "技术告警翻译",
                "prompt": "将下面句子译为简洁中文，保留数字和参数名：Retry aborted after 3 attempts when `keep_alive` is set to 0.",
                "rules": {
                    "must_include": ["3", "keep_alive", "0"],
                    "must_exclude": ["翻译如下"],
                    "regex": "",
                    "json_valid": False,
                    "json_keys": [],
                    "max_chars": 200,
                },
                "required_checks": ["must_include[0]", "must_include[1]"],
                "expected": None,
                "comparison": {"mode": "rubric", "abs_tolerance": {}, "critical_fields": [], "allow_extra": True},
                "rubric": "术语准确、保留数字 3 与 0 及 `keep_alive`，句式自然无翻译腔。",
                "critical": True,
            }
        ],
    },
    "extract": {
        "label": "结构化 JSON 抽取",
        "idea": "从业务工单与日志中精确抽取指定字段，原文缺失填 null，只输出严格 JSON。",
        "system_prompt": (
            "你是结构化信息抽取引擎。严格依据原文提取指定字段，严禁编造原文未出现的值；"
            "缺失字段填 null，只输出单个合法 JSON 对象，不要包含 Markdown 代码块或任何解释。"
        ),
        "few_shots": [
            {
                "user": "工单：2号空压机气压偏低，当前值未知，已派单。提取设备、压力和状态，只输出 JSON。",
                "assistant": '{"设备": "2号空压机", "压力": null, "状态": "已派单"}',
            }
        ],
        "params": {**DEFAULT_PARAMS, "temperature": 0.1, "top_p": 0.85},
        "cases": [
            {
                "id": "tpl-ext-1",
                "group_id": "tpl-ext-g1",
                "source": "template",
                "split": "dev",
                "title": "主轴过热并停机",
                "prompt": "3号数控机床主轴温度达到85℃，操作员已停机。提取设备、温度和状态，温度用摄氏度数值表示，只输出 JSON。",
                "rules": {
                    "must_include": [],
                    "must_exclude": ["```"],
                    "regex": "",
                    "json_valid": True,
                    "json_keys": ["设备", "温度", "状态"],
                    "max_chars": 300,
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
        ],
    },
    "writing": {
        "label": "长文写作与公文润色",
        "idea": "按清晰结构输出精炼中文报告或公文，杜绝空话套话，控制篇幅并突出结论。",
        "system_prompt": (
            "你是资深中文编辑。写作坚持结论先行、条理分明、用词克制准确，"
            "杜绝“总而言之”“值得一提的是”等套话，严格遵守字数与格式要求。"
        ),
        "few_shots": [],
        "params": {**DEFAULT_PARAMS, "temperature": 0.5, "top_p": 0.9},
        "cases": [
            {
                "id": "tpl-wr-1",
                "group_id": "tpl-wr-g1",
                "source": "template",
                "split": "dev",
                "title": "故障复盘摘要",
                "prompt": "把以下零散记录改写成 120 字以内的简明复盘结论：昨晚 22:10 备份任务占满磁盘，导致本地模型加载失败；22:35 清理旧快照后恢复，后续将开启空间预警。",
                "rules": {
                    "must_include": ["22:10", "22:35"],
                    "must_exclude": ["总而言之", "综上所述"],
                    "regex": "",
                    "json_valid": False,
                    "json_keys": [],
                    "max_chars": 150,
                },
                "required_checks": ["max_chars"],
                "expected": None,
                "comparison": {"mode": "rubric", "abs_tolerance": {}, "critical_fields": [], "allow_extra": True},
                "rubric": "结论先行，包含时间点、根因、恢复动作和后续改进，简洁无套话。",
                "critical": True,
            }
        ],
    },
    "custom": {
        "label": "空白自定义",
        "idea": "",
        "system_prompt": "",
        "few_shots": [],
        "params": dict(DEFAULT_PARAMS),
        "cases": [],
    },
}


def canonical_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_json(obj):
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def normalize_text(text):
    if not isinstance(text, str):
        return ""
    norm = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", norm).strip()


def validate_params(raw):
    raw = raw if isinstance(raw, dict) else {}
    out = dict(DEFAULT_PARAMS)
    warnings = []
    specs = {
        "temperature": (float, 0.0, 2.0),
        "top_p": (float, 0.05, 1.0),
        "repeat_penalty": (float, 0.8, 2.0),
        "num_ctx": (int, 512, 131072),
        "max_tokens": (int, 32, 8192),
    }
    for key, (kind, lo, hi) in specs.items():
        if key not in raw or raw[key] is None:
            continue
        val = raw[key]
        if isinstance(val, bool):
            warnings.append(f"参数 {key} 类型无效，已回退默认")
            continue
        try:
            num = kind(val) if kind is float else int(round(float(val)))
            if isinstance(num, float) and not math.isfinite(num):
                raise ValueError("non-finite")
        except (TypeError, ValueError):
            warnings.append(f"参数 {key} 无法解析，已回退默认")
            continue
        clamped = max(lo, min(hi, num))
        if clamped != num:
            warnings.append(f"参数 {key} 越界 ({num})，已裁剪为 {clamped}")
        out[key] = clamped
    if "seed" in raw:
        seed = raw["seed"]
        if seed is None or seed == "":
            out["seed"] = None
        elif isinstance(seed, bool):
            warnings.append("参数 seed 类型无效，已回退默认")
        else:
            try:
                out["seed"] = int(seed)
            except (TypeError, ValueError):
                warnings.append("参数 seed 无法解析，已回退默认")
    return out, warnings


def available_rule_ids(rules):
    rules = rules or {}
    ids = set()
    for i, item in enumerate(rules.get("must_include") or []):
        if isinstance(item, str) and item.strip():
            ids.add(f"must_include[{i}]")
    for i, item in enumerate(rules.get("must_exclude") or []):
        if isinstance(item, str) and item.strip():
            ids.add(f"must_exclude[{i}]")
    if isinstance(rules.get("regex"), str) and rules["regex"].strip():
        ids.add("regex")
    if rules.get("json_valid"):
        ids.add("json_valid")
        for i, key in enumerate(rules.get("json_keys") or []):
            if isinstance(key, str) and key.strip():
                ids.add(f"json_keys[{i}]")
    if rules.get("max_chars") is not None:
        ids.add("max_chars")
    return ids


def _check_finite(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError("数值不允许为 NaN 或 Infinity")
    if isinstance(obj, dict):
        for v in obj.values():
            _check_finite(v)
    elif isinstance(obj, list):
        for v in obj:
            _check_finite(v)


def validate_case(case, allow_exploratory=False):
    if not isinstance(case, dict):
        raise ValueError("测试题必须为字典")
    out = deepcopy(case)
    raw_id = out.get("id")
    if "id" in out and raw_id is not None:
        out["id"] = str(raw_id).strip()
    else:
        out["id"] = uuid.uuid4().hex[:8]
    out["title"] = str(out.get("title") or out["id"]).strip()
    out["prompt"] = str(out.get("prompt") or "").strip()
    if not out["prompt"]:
        raise ValueError(f"题目 {out['title']} 缺少题干 prompt")
    split = out.get("split") or "dev"
    if split not in ("dev", "test"):
        raise ValueError(f"无效的数据集划分：{split}")
    out["split"] = split
    out["group_id"] = normalize_text(str(out.get("group_id") or "")) or normalize_text(out["id"])
    out["source"] = str(out.get("source") or "manual").strip()
    out["critical"] = bool(out.get("critical", False))
    out["rubric"] = str(out.get("rubric") or "").strip()

    raw_rules = out.get("rules") or {}
    if not isinstance(raw_rules, dict):
        raise ValueError("rules 必须为对象")
    rules = {
        "must_include": [str(x).strip() for x in (raw_rules.get("must_include") or []) if str(x).strip()],
        "must_exclude": [str(x).strip() for x in (raw_rules.get("must_exclude") or []) if str(x).strip()],
        "regex": str(raw_rules.get("regex") or "").strip(),
        "json_valid": bool(raw_rules.get("json_valid", False)),
        "json_keys": [str(x).strip() for x in (raw_rules.get("json_keys") or []) if str(x).strip()],
        "max_chars": raw_rules.get("max_chars"),
    }
    if rules["regex"]:
        try:
            re.compile(rules["regex"])
        except re.error as exc:
            raise ValueError(f"正则表达式无效：{exc}") from exc
    if rules["max_chars"] is not None:
        if isinstance(rules["max_chars"], bool) or not isinstance(rules["max_chars"], int) or rules["max_chars"] <= 0:
            raise ValueError("max_chars 必须为正整数")
    out["rules"] = rules

    valid_ids = available_rule_ids(rules)
    req = list(out.get("required_checks") or [])
    for rid in req:
        if rid not in valid_ids:
            raise ValueError(f"必须项规则 ID 无法解析：{rid}")
    out["required_checks"] = req

    raw_cmp = out.get("comparison") or {}
    mode = raw_cmp.get("mode") or ("fields" if isinstance(out.get("expected"), dict) else "exact" if isinstance(out.get("expected"), str) and out["expected"] else "rubric" if out["rubric"] else "rules_only")
    if mode not in ("exact", "fields", "rubric", "rules_only"):
        raise ValueError(f"无效的 comparison.mode：{mode}")
    tol = raw_cmp.get("abs_tolerance") or {}
    if not isinstance(tol, dict):
        raise ValueError("abs_tolerance 必须为字典")
    for k, v in tol.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise ValueError(f"字段 {k} 的容差无效（不能为负数或非有限数值）")
    crit_fields = [str(k) for k in (raw_cmp.get("critical_fields") or [])]
    allow_extra = bool(raw_cmp.get("allow_extra", True))
    min_field_ratio = raw_cmp.get("min_field_ratio", 1.0)
    if isinstance(min_field_ratio, bool) or not isinstance(min_field_ratio, (int, float)) or not 0 < min_field_ratio <= 1.0:
        raise ValueError("min_field_ratio 必须在 (0, 1] 范围内")

    expected = out.get("expected", None)
    if expected is not None:
        _check_finite(expected)
    if mode == "fields":
        if not isinstance(expected, dict) or not expected:
            raise ValueError("fields 模式必须提供非空的 expected JSON 对象")
        for k in tol:
            if k not in expected:
                raise ValueError(f"abs_tolerance 指向了不存在的参考键：{k}")
        for k in crit_fields:
            if k not in expected:
                raise ValueError(f"critical_fields 指向了不存在的参考键：{k}")
    elif mode == "exact":
        if not isinstance(expected, str):
            raise ValueError("exact 模式必须提供字符串 expected")
    elif mode == "rules_only":
        if not valid_ids:
            if not allow_exploratory:
                raise ValueError("rules_only 模式至少需要配置一条有效确定性规则")
            out["missing_criteria"] = True
    elif mode == "rubric":
        if not out["rubric"]:
            if not allow_exploratory:
                raise ValueError("rubric 模式必须填写非空的评分要点 Rubric")
            out["missing_criteria"] = True

    out["comparison"] = {
        "mode": mode,
        "abs_tolerance": dict(tol),
        "critical_fields": crit_fields,
        "allow_extra": allow_extra,
        "min_field_ratio": float(min_field_ratio),
    }
    return out


def validate_case_ids(cases):
    seen = set()
    for case in cases:
        cid = str(case.get("id") or "").strip()
        if not cid or cid in seen:
            raise ValueError(f"题目 ID 为空或重复：{cid!r}")
        seen.add(cid)


def split_dataset_by_group(cases, seed=42, dev_ratio=0.8):
    validated = [validate_case(c) for c in cases]
    validate_case_ids(validated)
    groups = defaultdict(list)
    for item in validated:
        groups[item["group_id"]].append(item)
    ordered_ids = sorted(groups.keys())
    if len(ordered_ids) < 2 or dev_ratio >= 1.0:
        for item in validated:
            item["split"] = "dev"
        return validated, {
            "seed": seed, "group_count": len(ordered_ids),
            "dev_groups": len(ordered_ids), "test_groups": 0,
            "dev_count": len(validated), "test_count": 0,
        }
    rng = random.Random(seed)
    shuffled = list(ordered_ids)
    rng.shuffle(shuffled)
    dev_group_count = max(1, min(len(shuffled) - 1, round(len(shuffled) * dev_ratio)))
    dev_set = set(shuffled[:dev_group_count])
    for item in validated:
        item["split"] = "dev" if item["group_id"] in dev_set else "test"
    dev_n = sum(1 for c in validated if c["split"] == "dev")
    test_n = len(validated) - dev_n
    return validated, {
        "seed": seed, "group_count": len(ordered_ids),
        "dev_groups": len(dev_set), "test_groups": len(ordered_ids) - len(dev_set),
        "dev_count": dev_n, "test_count": test_n,
    }


def check_leakage(cases, system_prompt="", few_shots=(), near_threshold=0.90, *, include_near=True):
    dev = [c for c in cases if (c.get("split") or "dev") == "dev"]
    test = [c for c in cases if (c.get("split") or "dev") == "test"]
    hard_leaks = []
    near_duplicates = []

    dev_groups = {normalize_text(c.get("group_id")) for c in dev}
    dev_norms = [(c.get("id"), normalize_text(c.get("prompt", ""))) for c in dev]
    exact = defaultdict(list)
    for did, norm in dev_norms:
        exact[norm].append(did)
    short_matches = []
    fs_norms = [(i, normalize_text(fs.get("user", ""))) for i, fs in enumerate(few_shots or []) if fs.get("user")]
    sys_norm = normalize_text(system_prompt or "")

    for tc in test:
        tid = tc.get("id")
        tgid = normalize_text(tc.get("group_id"))
        tnorm = normalize_text(tc.get("prompt", ""))
        if tgid and tgid in dev_groups:
            hard_leaks.append({"kind": "group", "test_id": tid, "detail": f"来源组 {tgid} 同时出现在 dev 和 test"})
        if tnorm:
            for did in exact.get(tnorm, ()):
                hard_leaks.append({"kind": "prompt", "test_id": tid, "dev_id": did, "detail": f"题干与开发题 {did} 规范化后完全重合"})
        if include_near and tnorm:
            for did, dnorm in dev_norms:
                if not dnorm or dnorm == tnorm:
                    continue
                # Both bounds dominate ratio(), so filtering cannot lose matches.
                if 2 * min(len(tnorm), len(dnorm)) < near_threshold * (len(tnorm) + len(dnorm)):
                    continue
                matcher = difflib.SequenceMatcher(None, tnorm, dnorm)
                if matcher.quick_ratio() < near_threshold:
                    continue
                ratio = matcher.ratio()
                if ratio >= near_threshold:
                    near_duplicates.append({"test_id": tid, "dev_id": did, "similarity": round(ratio, 4)})
        for idx, fnorm in fs_norms:
            if tnorm and tnorm == fnorm:
                hard_leaks.append({"kind": "few_shot", "test_id": tid, "detail": f"保留题与第 {idx + 1} 组少样本输入重合"})
        if tnorm and len(tnorm) >= 12 and tnorm in sys_norm:
            hard_leaks.append({"kind": "system_prompt", "test_id": tid, "detail": "保留题整段题干出现在系统指令中"})

        elif tnorm and tnorm in sys_norm:
            short_matches.append(tid)

    return {"hard_leaks": hard_leaks, "near_duplicates": near_duplicates,
            "short_matches": short_matches}


def freeze_dataset(dataset_id, version, cases, split_seed=42, resolutions=()):
    validated = [validate_case(c) for c in cases]
    validate_case_ids(validated)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "id": str(dataset_id),
        "version": int(version),
        "split_seed": int(split_seed),
        "cases": validated,
        "resolutions": list(resolutions or []),
    }
    digest = sha256_json(payload)
    return {**payload, "digest": digest, "frozen_at": int(time.time())}


def exposure_fingerprints(dataset):
    fps = set()
    for c in dataset.get("cases") or []:
        if c.get("split") != "test":
            continue
        p_norm = normalize_text(c.get("prompt", ""))
        if p_norm:
            fps.add(("prompt", hashlib.sha256(p_norm.encode("utf-8")).hexdigest()))
        gid = normalize_text(c.get("group_id", ""))
        if gid:
            fps.add(("group", hashlib.sha256(gid.encode("utf-8")).hexdigest()))
    return sorted(fps)


def new_profile(name="新领域方案", template="custom", idea=""):
    tpl = TEMPLATES.get(template, TEMPLATES["custom"])
    now = int(time.time())
    pid = uuid.uuid4().hex
    ds_id = f"ds-{pid[:12]}"
    cases = [validate_case(c) for c in deepcopy(tpl["cases"])]
    return {
        "schema_version": SCHEMA_VERSION,
        "id": pid,
        "name": name.strip() or "新领域方案",
        "version": 0,
        "parent_version": None,
        "idea": idea if idea else tpl["idea"],
        "template": template if template in TEMPLATES else "custom",
        "system_prompt": tpl["system_prompt"],
        "few_shots": deepcopy(tpl["few_shots"]),
        "params": dict(tpl["params"]),
        "dataset_id": ds_id,
        "dataset_version": 0,
        "cases": cases,
        "updated_at": now,
    }


def _profile_content_digest(profile):
    core_fields = {
        "name": profile.get("name"),
        "idea": profile.get("idea"),
        "template": profile.get("template"),
        "system_prompt": profile.get("system_prompt"),
        "few_shots": profile.get("few_shots") or [],
        "params": profile.get("params") or {},
        "dataset_id": profile.get("dataset_id"),
        "dataset_version": profile.get("dataset_version"),
        "cases": [c for c in (profile.get("cases") or []) if (c.get("split") or "dev") == "dev"],
    }
    return sha256_json(core_fields)


class TunerStore:
    def __init__(self, db: sqlite3.Connection):
        self.db = db

    def init_schema(self):
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS tuner_profiles(
            id TEXT PRIMARY KEY, name TEXT NOT NULL,
            updated_at INTEGER NOT NULL, data TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tuner_profile_versions(
            profile_id TEXT NOT NULL, version INTEGER NOT NULL, data TEXT NOT NULL,
            PRIMARY KEY(profile_id, version)
        );
        CREATE TABLE IF NOT EXISTS tuner_datasets(
            id TEXT NOT NULL, version INTEGER NOT NULL, digest TEXT NOT NULL,
            data TEXT NOT NULL, PRIMARY KEY(id, version)
        );
        CREATE TABLE IF NOT EXISTS tuner_exposures(
            fingerprint TEXT NOT NULL, kind TEXT NOT NULL, run_id TEXT NOT NULL,
            created_at INTEGER NOT NULL, PRIMARY KEY(fingerprint, kind, run_id)
        );
        CREATE TABLE IF NOT EXISTS tuner_snapshots(
            id TEXT PRIMARY KEY, digest TEXT NOT NULL, data TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tuner_runs(
            id TEXT PRIMARY KEY, profile_id TEXT NOT NULL,
            created_at INTEGER NOT NULL, data TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_tuner_runs_profile
            ON tuner_runs(profile_id, created_at DESC);
        CREATE TABLE IF NOT EXISTS tuner_observations(
            run_id TEXT NOT NULL, case_id TEXT NOT NULL, repeat_index INTEGER NOT NULL,
            arm_id TEXT NOT NULL, attempt INTEGER NOT NULL, data TEXT NOT NULL,
            PRIMARY KEY(run_id, case_id, repeat_index, arm_id, attempt)
        );
        CREATE TABLE IF NOT EXISTS tuner_reviews(
            run_id TEXT NOT NULL, target_id TEXT NOT NULL,
            revision INTEGER NOT NULL, data TEXT NOT NULL,
            PRIMARY KEY(run_id, target_id, revision)
        );
        CREATE TABLE IF NOT EXISTS tuner_deliveries(
            id TEXT PRIMARY KEY, run_id TEXT, created_at INTEGER NOT NULL, data TEXT NOT NULL
        );
        """)
        recovered = 0
        with self.db:
            rows = list(self.db.execute("SELECT id, data FROM tuner_runs"))
            for run_id, raw in rows:
                item = json.loads(raw)
                if item.get("status") == "running":
                    item["status"] = "aborted"
                    item["abort_reason"] = item.get("abort_reason") or "应用重启时检测到未完成运行"
                    item["finished_at"] = item.get("finished_at") or int(time.time())
                    self.db.execute("UPDATE tuner_runs SET data=? WHERE id=?", (canonical_json(item), run_id))
                    recovered += 1
        return recovered

    def migrate_legacy_profile(self, data):
        out = deepcopy(data)
        out.setdefault("schema_version", SCHEMA_VERSION)
        out.setdefault("id", uuid.uuid4().hex)
        out.setdefault("name", "未命名方案")
        out.setdefault("version", 1)
        out.setdefault("parent_version", None)
        out.setdefault("idea", "")
        out.setdefault("template", "custom")
        out.setdefault("system_prompt", "")
        out.setdefault("few_shots", [])
        params, _ = validate_params(out.get("params") or {})
        out["params"] = params
        out.setdefault("dataset_id", f"ds-{out['id'][:12]}")
        out.setdefault("dataset_version", 0)
        migrated_cases = []
        for idx, c in enumerate(out.get("cases") or []):
            item = deepcopy(c)
            item.setdefault("id", f"legacy-{idx + 1}")
            item.setdefault("group_id", item["id"])
            item.setdefault("source", "legacy")
            item["split"] = "dev"
            if item.get("prompt"):
                migrated_cases.append(validate_case(item, allow_exploratory=True))
        out["cases"] = migrated_cases
        out["updated_at"] = int(out.get("updated_at") or time.time())
        return out

    def save_profile(self, profile, parent_version=None):
        prof = deepcopy(profile)
        prof["schema_version"] = SCHEMA_VERSION
        prof["id"] = str(prof.get("id") or uuid.uuid4().hex)
        prof["name"] = str(prof.get("name") or "未命名方案").strip()
        params, _ = validate_params(prof.get("params") or {})
        prof["params"] = params
        few_shots = []
        for fs in (prof.get("few_shots") or [])[:8]:
            if isinstance(fs, dict) and str(fs.get("user", "")).strip():
                few_shots.append({"user": str(fs["user"]), "assistant": str(fs.get("assistant", ""))})
        prof["few_shots"] = few_shots
        dev_cases = [validate_case({**c, "split": "dev"}) for c in (prof.get("cases") or []) if (c.get("split") or "dev") == "dev"]
        prof["cases"] = dev_cases

        existing = self.get_profile(prof["id"])
        now = int(time.time())
        if existing:
            if _profile_content_digest(existing) == _profile_content_digest(prof):
                return existing
            prev_ver = int(existing.get("version") or 1)
            prof["parent_version"] = parent_version if parent_version is not None else prev_ver
            prof["version"] = prev_ver + 1
        else:
            prof["parent_version"] = parent_version
            prof["version"] = max(1, int(prof.get("version") or 1))
        prof["updated_at"] = now
        blob = canonical_json(prof)
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO tuner_profiles(id, name, updated_at, data) VALUES(?,?,?,?)",
                (prof["id"], prof["name"], now, blob),
            )
            self.db.execute(
                "INSERT OR REPLACE INTO tuner_profile_versions(profile_id, version, data) VALUES(?,?,?)",
                (prof["id"], prof["version"], blob),
            )
        return prof

    def get_profile(self, profile_id):
        row = self.db.execute("SELECT data FROM tuner_profiles WHERE id=?", (profile_id,)).fetchone()
        if not row:
            return None
        data = json.loads(row[0])
        return self.migrate_legacy_profile(data) if data.get("schema_version", 1) < SCHEMA_VERSION else data

    def list_profiles(self):
        rows = self.db.execute("SELECT data FROM tuner_profiles ORDER BY updated_at DESC").fetchall()
        out = []
        for (raw,) in rows:
            data = json.loads(raw)
            out.append(self.migrate_legacy_profile(data) if data.get("schema_version", 1) < SCHEMA_VERSION else data)
        return out

    def delete_profile(self, profile_id):
        with self.db:
            self.db.execute("DELETE FROM tuner_profiles WHERE id=?", (profile_id,))

    def save_dataset(self, dataset):
        existing = self.db.execute(
            "SELECT digest FROM tuner_datasets WHERE id=? AND version=?",
            (dataset["id"], int(dataset["version"])),
        ).fetchone()
        if existing and existing[0] != dataset["digest"]:
            raise ValueError(f"禁止覆写已冻结的不可变题集 {dataset['id']} v{dataset['version']}")
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO tuner_datasets(id, version, digest, data) VALUES(?,?,?,?)",
                (dataset["id"], int(dataset["version"]), dataset["digest"], canonical_json(dataset)),
            )

    def get_dataset(self, dataset_id, version):
        row = self.db.execute(
            "SELECT data FROM tuner_datasets WHERE id=? AND version=?",
            (dataset_id, int(version)),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def latest_dataset(self, dataset_id):
        row = self.db.execute(
            "SELECT data FROM tuner_datasets WHERE id=? ORDER BY version DESC LIMIT 1",
            (dataset_id,),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def record_exposures(self, fingerprints, run_id, created_at=None):
        ts = int(created_at if created_at is not None else time.time())
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO tuner_exposures(fingerprint, kind, run_id, created_at) VALUES(?,?,?,?)",
                [(fp, kind, run_id, ts) for kind, fp in fingerprints],
            )

    def find_exposures(self, fingerprints):
        if not fingerprints:
            return []
        hits = []
        for kind, fp in fingerprints:
            for run_id, ts in self.db.execute(
                "SELECT run_id, created_at FROM tuner_exposures WHERE fingerprint=? AND kind=?",
                (fp, kind),
            ):
                hits.append({"kind": kind, "fingerprint": fp, "run_id": run_id, "created_at": ts})
        return hits

    def save_snapshot(self, snapshot):
        snap = deepcopy(snapshot)
        snap.setdefault("schema_version", SCHEMA_VERSION)
        sid = str(snap.get("id") or uuid.uuid4().hex)
        snap["id"] = sid
        digest = snap.get("digest") or sha256_json(snap)
        snap["digest"] = digest
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO tuner_snapshots(id, digest, data) VALUES(?,?,?)",
                (sid, digest, canonical_json(snap)),
            )
        return sid

    def get_snapshot(self, snapshot_id):
        row = self.db.execute("SELECT data FROM tuner_snapshots WHERE id=?", (snapshot_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def save_run(self, run):
        item = deepcopy(run)
        item.setdefault("schema_version", SCHEMA_VERSION)
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO tuner_runs(id, profile_id, created_at, data) VALUES(?,?,?,?)",
                (item["id"], item["profile_id"], int(item["created_at"]), canonical_json(item)),
            )

    def get_run(self, run_id):
        row = self.db.execute("SELECT data FROM tuner_runs WHERE id=?", (run_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def list_runs(self, profile_id=None, limit=200):
        if profile_id:
            rows = self.db.execute(
                "SELECT data FROM tuner_runs WHERE profile_id=? ORDER BY created_at DESC LIMIT ?",
                (profile_id, int(limit)),
            ).fetchall()
        else:
            rows = self.db.execute(
                "SELECT data FROM tuner_runs ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def save_observation(self, obs):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO tuner_observations(run_id, case_id, repeat_index, arm_id, attempt, data) VALUES(?,?,?,?,?,?)",
                (obs["run_id"], obs["case_id"], int(obs["repeat_index"]), obs["arm_id"], int(obs.get("attempt", 1)), canonical_json(obs)),
            )

    def list_observations(self, run_id):
        rows = self.db.execute(
            "SELECT data FROM tuner_observations WHERE run_id=? ORDER BY repeat_index, case_id, arm_id, attempt",
            (run_id,),
        ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def append_review_and_update_run(self, review, updated_run):
        rev = deepcopy(review)
        rev.setdefault("schema_version", SCHEMA_VERSION)
        run = deepcopy(updated_run)
        run.setdefault("schema_version", SCHEMA_VERSION)
        with self.db:
            self.db.execute(
                "INSERT INTO tuner_reviews(run_id, target_id, revision, data) VALUES(?,?,?,?)",
                (rev["run_id"], rev["target_id"], int(rev["revision"]), canonical_json(rev)),
            )
            self.db.execute(
                "UPDATE tuner_runs SET data=? WHERE id=?",
                (canonical_json(run), run["id"]),
            )

    def list_reviews(self, run_id):
        rows = self.db.execute(
            "SELECT data FROM tuner_reviews WHERE run_id=? ORDER BY target_id, revision",
            (run_id,),
        ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def save_delivery(self, delivery):
        item = deepcopy(delivery)
        item.setdefault("schema_version", SCHEMA_VERSION)
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO tuner_deliveries(id, run_id, created_at, data) VALUES(?,?,?,?)",
                (item["id"], item.get("run_id"), int(item["created_at"]), canonical_json(item)),
            )

    def list_deliveries(self, profile_id=None):
        rows = self.db.execute("SELECT data FROM tuner_deliveries ORDER BY created_at DESC").fetchall()
        items = [json.loads(r[0]) for r in rows]
        if profile_id:
            items = [d for d in items if d.get("profile_id") == profile_id]
        return items

    def prune_runs(self, per_profile=50, global_limit=200):
        all_runs = [json.loads(r[0]) for r in self.db.execute("SELECT data FROM tuner_runs ORDER BY created_at DESC")]
        delivery_run_ids = set()
        for (raw,) in self.db.execute("SELECT data FROM tuner_deliveries"):
            d = json.loads(raw)
            for key in ("run_id", "regression_run_id"):
                if d.get(key):
                    delivery_run_ids.add(d[key])

        protected = {
            r["id"] for r in all_runs
            if r.get("status") == "running" or r.get("pinned") or r["id"] in delivery_run_ids
        }
        to_delete = set()
        by_prof = defaultdict(list)
        for r in all_runs:
            by_prof[r["profile_id"]].append(r)
        for pid, items in by_prof.items():
            if len(items) > per_profile:
                for r in items[per_profile:]:
                    if r["id"] not in protected:
                        to_delete.add(r["id"])
        remaining = [r for r in all_runs if r["id"] not in to_delete]
        if len(remaining) > global_limit:
            for r in remaining[global_limit:]:
                if r["id"] not in protected:
                    to_delete.add(r["id"])

        kept_snapshots = {r.get("snapshot_id") for r in all_runs if r["id"] not in to_delete and r.get("snapshot_id")}
        with self.db:
            for rid in to_delete:
                self.db.execute("DELETE FROM tuner_observations WHERE run_id=?", (rid,))
                self.db.execute("DELETE FROM tuner_reviews WHERE run_id=?", (rid,))
                self.db.execute("DELETE FROM tuner_runs WHERE id=?", (rid,))
            for (sid,) in list(self.db.execute("SELECT id FROM tuner_snapshots")):
                if sid not in kept_snapshots:
                    self.db.execute("DELETE FROM tuner_snapshots WHERE id=?", (sid,))
        still_over = max(0, (len(all_runs) - len(to_delete)) - global_limit)
        return {"deleted": len(to_delete), "protected": len(protected), "still_over_limit": still_over}
