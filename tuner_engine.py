"""Loopback inference adapter, draft/suggest, ablation/repeat experiment engine,
and post-delivery materialization & artifact regression."""
from copy import deepcopy
import http.client
import json
import os
from pathlib import Path
import platform
import re
import socket
import sys
import time
import uuid

from engines import Client, LLAMA, OLLAMA, PORTS, STUDIO
import tuner_data as td
import tuner_score as ts

MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB safety cap
BAKED_PARAM_KEYS = ("temperature", "top_p", "repeat_penalty", "num_ctx")
FEW_SHOT_MODES = ("native_messages", "fold_to_system", "system_only")


class FatalBackendError(RuntimeError):
    """Unrecoverable connection, auth, or identity error that aborts the run."""


def _http_json(backend, port, path, payload=None, timeout=180, auth=True):
    if backend not in PORTS or not 1 <= int(port) <= 65535:
        raise FatalBackendError("请检查后端和端口号")
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=timeout)
    headers = {"Content-Type": "application/json"}
    token = None if backend == OLLAMA else os.getenv("LM_API_TOKEN" if backend == STUDIO else "LLAMA_API_KEY")
    if token and auth:
        headers["Authorization"] = "Bearer " + token
    try:
        conn.request(
            "GET" if payload is None else "POST",
            path,
            None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers,
        )
        resp = conn.getresponse()
        if 300 <= resp.status < 400:
            raise FatalBackendError("拒绝服务端重定向请求")
        raw = resp.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            return resp.status, None, "response_too_large"
        if resp.status == 401:
            raise FatalBackendError("HTTP 401 需要有效的 API 令牌，请检查环境变量")
        try:
            parsed = json.loads(raw.decode("utf-8", errors="replace")) if raw else {}
        except json.JSONDecodeError:
            parsed = {"raw": raw.decode("utf-8", errors="replace")[:300]}
        return resp.status, parsed, ""
    except (ConnectionRefusedError, ConnectionResetError) as exc:
        raise FatalBackendError(f"无法连接本机后端 127.0.0.1:{port}：{exc}") from exc
    except (TimeoutError, socket.timeout):
        return 0, None, "timeout"
    except OSError as exc:
        raise FatalBackendError(f"本机网络异常：{exc}") from exc
    finally:
        conn.close()


def _model_identity(row):
    return (row.backend, row.port, row.key, row.state, row.instance, row.kind)


def check_local_model(row):
    client = Client(row.backend, row.port)
    if row.state not in ("loaded", "single") or row.kind != "llm":
        raise FatalBackendError("请选择已加载的本地对话模型")
    live_rows = client.models()
    if _model_identity(row) not in {_model_identity(r) for r in live_rows}:
        raise FatalBackendError("模型状态已变化或未加载，请刷新列表后重试")
    if "cloud" in row.key.lower():
        raise FatalBackendError("仅支持本地模型，拒绝云端模型")
    meta = {
        "backend": row.backend,
        "port": row.port,
        "model": row.key,
        "target": row.target,
        "digest": "unknown",
        "quantization": "unknown",
        "template": "unknown",
        "parameters": "",
        "system": "",
        "num_ctx": "unknown",
    }
    if row.backend == OLLAMA:
        tags = client.call("/api/tags").get("models") or []
        for t in tags:
            if t.get("name") == row.key:
                if t.get("remote_host") or t.get("remote_model"):
                    raise FatalBackendError("仅支持本地模型，拒绝远程模型")
                meta["digest"] = t.get("digest") or "unknown"
                break
        info = client.call("/api/show", {"model": row.key})
        if info.get("remote_host") or info.get("remote_model"):
            raise FatalBackendError("仅支持本地模型，拒绝远程模型")
        details = info.get("details") or {}
        meta["quantization"] = details.get("quantization_level") or "unknown"
        meta["template"] = info.get("template") or "unknown"
        meta["parameters"] = info.get("parameters") or ""
        meta["system"] = info.get("system") or ""
        m = re.search(r"(?:^|\n)\s*num_ctx\s+(\d+)", meta["parameters"])
        if m:
            meta["num_ctx"] = int(m.group(1))
    return meta


def chat_once(row, messages, params, timeout=180):
    params = params or {}
    evidence = {}
    start = time.perf_counter()

    if row.backend == OLLAMA:
        opts = {}
        mapping = [
            ("temperature", "temperature"),
            ("top_p", "top_p"),
            ("repeat_penalty", "repeat_penalty"),
            ("num_ctx", "num_ctx"),
            ("max_tokens", "num_predict"),
            ("seed", "seed"),
        ]
        for pkey, okey in mapping:
            if pkey in params and params[pkey] is not None:
                opts[okey] = params[pkey]
                evidence[pkey] = {"planned": params[pkey], "sent": params[pkey], "effective": params[pkey], "source": "observed"}
        payload = {"model": row.target, "messages": messages, "stream": False, "options": opts}
        status, data, net_err = _http_json(row.backend, row.port, "/api/chat", payload, timeout=timeout)
        elapsed = round(time.perf_counter() - start, 3)
        if net_err:
            return {"text": "", "thinking": "", "raw": "", "finish_reason": "", "truncated": False,
                    "error": net_err, "seconds": elapsed, "request": payload, "param_evidence": evidence}
        if not 200 <= status < 300 or not isinstance(data, dict) or data.get("error"):
            return {"text": "", "thinking": "", "raw": str(data)[:300], "finish_reason": "", "truncated": False,
                    "error": f"http_{status}", "seconds": elapsed, "request": payload, "param_evidence": evidence}
        msg = data.get("message") or {}
        raw_content = msg.get("content") or ""
        thinking_field = msg.get("thinking") or ""
        finish_reason = data.get("done_reason") or ""
    else:
        payload = {"model": row.target, "messages": messages, "stream": False}
        for pkey in ("temperature", "top_p", "max_tokens"):
            if pkey in params and params[pkey] is not None:
                payload[pkey] = params[pkey]
                evidence[pkey] = {"planned": params[pkey], "sent": params[pkey], "effective": "unknown", "source": "unknown"}
        if "seed" in params and params["seed"] is not None:
            payload["seed"] = params["seed"]
            evidence["seed"] = {"planned": params["seed"], "sent": params["seed"], "effective": "unknown", "source": "unknown"}
        if "repeat_penalty" in params and params["repeat_penalty"] is not None:
            if row.backend == LLAMA and params["repeat_penalty"] != 1.0:
                payload["repeat_penalty"] = params["repeat_penalty"]
                evidence["repeat_penalty"] = {"planned": params["repeat_penalty"], "sent": params["repeat_penalty"], "effective": "unknown", "source": "unknown"}
            else:
                evidence["repeat_penalty"] = {"planned": params["repeat_penalty"], "sent": None, "effective": "unsupported", "source": "unsupported"}
        if "num_ctx" in params and params["num_ctx"] is not None:
            evidence["num_ctx"] = {"planned": params["num_ctx"], "sent": None, "effective": "unsupported", "source": "unsupported"}
        status, data, net_err = _http_json(row.backend, row.port, "/v1/chat/completions", payload, timeout=timeout)
        elapsed = round(time.perf_counter() - start, 3)
        if net_err:
            return {"text": "", "thinking": "", "raw": "", "finish_reason": "", "truncated": False,
                    "error": net_err, "seconds": elapsed, "request": payload, "param_evidence": evidence}
        if not 200 <= status < 300 or not isinstance(data, dict) or data.get("error"):
            return {"text": "", "thinking": "", "raw": str(data)[:300], "finish_reason": "", "truncated": False,
                    "error": f"http_{status}", "seconds": elapsed, "request": payload, "param_evidence": evidence}
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return {"text": "", "thinking": "", "raw": str(data)[:300], "finish_reason": "", "truncated": False,
                    "error": "empty_response", "seconds": elapsed, "request": payload, "param_evidence": evidence}
        msg = choices[0].get("message") or {}
        raw_content = msg.get("content") or ""
        thinking_field = msg.get("reasoning_content") or msg.get("thinking") or ""
        finish_reason = choices[0].get("finish_reason") or ""

    ext = ts.extract_response(raw_content, thinking_field=thinking_field, finish_reason=finish_reason)
    return {
        "text": ext["text"],
        "thinking": ext["thinking"],
        "raw": raw_content[:8000],
        "finish_reason": finish_reason,
        "truncated": ext["truncated"],
        "error": ext["error"],
        "seconds": elapsed,
        "request": payload,
        "param_evidence": evidence,
    }


def draft_profile(row, idea, template_key="custom"):
    check_local_model(row)
    tpl = td.TEMPLATES.get(template_key, td.TEMPLATES["custom"])
    sys_msg = (
        "你是本地大模型领域适配设计师。根据用户想法，起草一套简洁、可落地的适配方案与 2-3 道开发验收题。\n"
        "只输出单个合法 JSON 对象，字段必须包含：\n"
        '{"system_prompt": str, "few_shots": [{"user": str, "assistant": str}], '
        '"params": {"temperature": float, "top_p": float, "repeat_penalty": float, "num_ctx": int, "max_tokens": int}, '
        '"cases": [{"title": str, "prompt": str, "rules": {"must_include": [str], "must_exclude": [str], "json_valid": bool, "json_keys": [str], "max_chars": int|null}, "rubric": str}]}'
    )
    user_msg = f"模板方向：{tpl['label']}\n用户领域想法：{idea.strip() or tpl['idea']}\n请严格输出 JSON。"
    resp = chat_once(row, [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                     {"temperature": 0.2, "max_tokens": 1536, "num_ctx": 4096, "seed": 42})
    if resp["error"]:
        raise RuntimeError(f"起草请求失败：{resp['error']}")
    data = ts.extract_balanced_json(resp["text"])
    if not isinstance(data, dict):
        raise ValueError("起草结果不是 JSON 对象")

    params, warnings = td.validate_params(data.get("params") or tpl["params"])
    few_shots = []
    for fs in (data.get("few_shots") or [])[:4]:
        if isinstance(fs, dict) and str(fs.get("user", "")).strip():
            few_shots.append({"user": str(fs["user"]).strip(), "assistant": str(fs.get("assistant", "")).strip()})

    cases = []
    for idx, raw_c in enumerate(data.get("cases") or []):
        if not isinstance(raw_c, dict) or not str(raw_c.get("prompt", "")).strip():
            continue
        item = {
            "id": f"draft-{uuid.uuid4().hex[:6]}",
            "group_id": f"draft-g{idx + 1}",
            "source": "model",
            "split": "dev",
            "title": str(raw_c.get("title") or f"起草题 {idx + 1}"),
            "prompt": str(raw_c["prompt"]).strip(),
            "rules": raw_c.get("rules") or {},
            "required_checks": [],
            "expected": raw_c.get("expected"),
            "comparison": raw_c.get("comparison") or {},
            "rubric": str(raw_c.get("rubric") or "").strip(),
            "critical": idx == 0,
        }
        try:
            cases.append(td.validate_case(item))
        except ValueError as exc:
            warnings.append(f"起草题 {item['title']} 校验失败已跳过：{exc}")

    return {
        "system_prompt": str(data.get("system_prompt") or "").strip(),
        "few_shots": few_shots,
        "params": params,
        "cases": cases,
        "warnings": warnings,
    }


def suggest_revision(row, profile, dev_observations, reviews=()):
    check_local_model(row)
    for o in dev_observations or []:
        if o.get("split") == "test":
            raise ValueError("禁止将保留测试集（test）观测数据传入修订建议")

    rev_map = ts._latest_reviews(reviews)
    scored = []
    for o in dev_observations or []:
        if o.get("arm_id") not in ("D", "C", "B"):
            continue
        cid = o.get("case_id")
        rev = rev_map.get(f"{cid}:{o.get('repeat_index', 0)}")
        has_note = bool(rev and (rev.get("note") or "").strip())
        base_won = bool(rev and rev.get("winner") in ("A", "baseline"))
        failed_req = bool(o.get("failed_required"))
        failed_task = o.get("task_pass") is False
        m_score = o.get("machine_score")
        low_score = m_score is not None and m_score < 80
        if not (has_note or base_won or failed_req or failed_task or low_score):
            continue
        priority = (
            0 if (has_note or base_won) else 1 if failed_req else 2 if failed_task else 3,
            m_score if m_score is not None else 0.0,
        )
        scored.append((priority, o, rev))

    scored.sort(key=lambda x: x[0])
    chosen = scored[:5]
    if not chosen:
        raise ValueError("当前开发评测没有需要修订的失败或低分题")

    case_blocks = []
    for idx, (_, o, rev) in enumerate(chosen, 1):
        failed_rules = [f"{lbl}:{msg}" for _, lbl, st, msg in (o.get("rule_details") or []) if st != "通过"]
        note = (rev.get("note") or "").strip() if rev else ""
        reply_excerpt = (o.get("text") or o.get("error") or "")[:700]
        case_blocks.append(
            f"【失败题 {idx}】{o.get('title', o.get('case_id'))}\n"
            f"题干：{(o.get('prompt') or '')[:300]}\n"
            f"当前回复截断：{reply_excerpt}\n"
            f"失败规则：{'; '.join(failed_rules) or '无'}\n"
            f"人工批注：{note or '无'}"
        )

    sys_msg = (
        "你是本地模型提示词与参数调优助手。基于当前方案和精选的开发集失败案例，给出最小必要修订。\n"
        "未涉及修改的 few_shots 和 params 必须保持原样输出，严禁随意删减原有示例。\n"
        '只输出单个合法 JSON：{"diagnosis": str, "system_prompt": str, "few_shots": [{"user": str, "assistant": str}], "params": dict}'
    )
    user_msg = (
        f"当前方案 system_prompt：\n{profile.get('system_prompt', '')[:1200]}\n\n"
        f"当前 few_shots：{json.dumps(profile.get('few_shots') or [], ensure_ascii=False)[:1200]}\n\n"
        f"当前 params：{json.dumps(profile.get('params') or {}, ensure_ascii=False)}\n\n"
        "以下为按优先级筛选的失败/低分开发题：\n" + "\n\n".join(case_blocks) + "\n\n请输出修订建议 JSON。"
    )
    resp = chat_once(row, [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                     {"temperature": 0.2, "max_tokens": 1536, "num_ctx": max(4096, int(profile.get("params", {}).get("num_ctx", 4096))), "seed": 42})
    if resp["error"]:
        raise RuntimeError(f"生成修订建议失败：{resp['error']}")
    data = ts.extract_balanced_json(resp["text"])
    if not isinstance(data, dict):
        raise ValueError("修订建议不是 JSON 对象")
    params, warnings = td.validate_params(data.get("params") or profile.get("params") or {})
    few_shots = profile.get("few_shots") or []
    if isinstance(data.get("few_shots"), list):
        parsed_fs = [
            {"user": str(fs["user"]), "assistant": str(fs.get("assistant", ""))}
            for fs in data["few_shots"][:8]
            if isinstance(fs, dict) and str(fs.get("user", "")).strip()
        ]
        few_shots = parsed_fs
    return {
        "diagnosis": str(data.get("diagnosis") or "").strip(),
        "system_prompt": str(data.get("system_prompt") if data.get("system_prompt") is not None else profile.get("system_prompt", "")).strip(),
        "few_shots": few_shots,
        "params": params,
        "warnings": warnings,
    }


def _arm_messages(arm_spec, prompt):
    msgs = []
    if arm_spec.get("system_prompt"):
        msgs.append({"role": "system", "content": arm_spec["system_prompt"]})
    for fs in arm_spec.get("few_shots") or []:
        msgs.append({"role": "user", "content": fs["user"]})
        msgs.append({"role": "assistant", "content": fs["assistant"]})
    msgs.append({"role": "user", "content": prompt})
    return msgs


def build_plan(profile, dataset, mode="quick_ab", repeat_count=1, seeds=None,
               judge_row=None, acceptance=None, p0_params=None, scoring_policy=None):
    if mode not in ("quick_ab", "ablation", "independent_test"):
        raise ValueError(f"不支持的实验模式：{mode}")
    split = "test" if mode == "independent_test" else "dev"
    td.validate_case_ids(dataset.get("cases") or [])
    cases = [td.validate_case(c) for c in (dataset.get("cases") or []) if c.get("split") == split]
    if not cases:
        raise ValueError(f"{split} 题集为空，无法启动实验")
    repeats = max(1, int(repeat_count))
    if seeds is None:
        base_seed = profile.get("params", {}).get("seed")
        start_seed = int(base_seed) if base_seed is not None else 42
        seed_list = [start_seed + i for i in range(repeats)]
    else:
        seed_list = [int(s) for s in seeds[:repeats]]
        while len(seed_list) < repeats:
            seed_list.append(42 + len(seed_list))

    p1 = dict(profile.get("params") or td.DEFAULT_PARAMS)
    # Align num_ctx & max_tokens in P0 to avoid unnecessary Ollama context reallocations
    p0 = {
        "temperature": 0.0,
        "num_ctx": p1.get("num_ctx", 4096),
        "max_tokens": p1.get("max_tokens", 512),
    }
    if p0_params:
        p0.update(p0_params)

    sys_p = profile.get("system_prompt") or ""
    fs_list = list(profile.get("few_shots") or [])
    arm_order = ["A", "B", "C", "D"] if mode == "ablation" else ["A", "D"]

    raw_specs = {
        "A": {"label": "基线", "system_prompt": "", "few_shots": [], "params": p0},
        "B": {"label": "仅指令", "system_prompt": sys_p, "few_shots": [], "params": p0},
        "C": {"label": "指令+示例", "system_prompt": sys_p, "few_shots": fs_list, "params": p0},
        "D": {"label": "完整候选", "system_prompt": sys_p, "few_shots": fs_list, "params": p1},
    }
    arm_specs = {}
    seen_sigs = {}
    for aid in arm_order:
        spec = deepcopy(raw_specs[aid])
        sig = td.sha256_json({"s": spec["system_prompt"], "f": spec["few_shots"], "p": spec["params"]})
        if sig in seen_sigs:
            spec["reused_from"] = seen_sigs[sig]
        else:
            spec["reused_from"] = None
            seen_sigs[sig] = aid
        arm_specs[aid] = spec

    return {
        "mode": mode,
        "purpose": "independent_test" if mode == "independent_test" else "dev",
        "split": split,
        "dataset_id": dataset.get("id"),
        "dataset_version": dataset.get("version"),
        "dataset_digest": dataset.get("digest"),
        "cases": cases,
        "case_order": [c["id"] for c in cases],
        "arms": arm_order,
        "arm_specs": arm_specs,
        "repeat_count": repeats,
        "seeds": seed_list,
        "judge_enabled": judge_row is not None,
        "judge_backend": judge_row.backend if judge_row else "",
        "judge_port": judge_row.port if judge_row else None,
        "judge_model": judge_row.target if judge_row else "",
        "scoring_policy": {"rubric_source": "judge" if judge_row else "human", "rubric_pass_line": 80, **(scoring_policy or {})},
        "acceptance_policy": {**ts.DEFAULT_ACCEPTANCE, **(acceptance or {})},
    }


def estimate_budget(plan, median_infer_sec=None, median_judge_sec=None):
    unique_arms = [aid for aid in plan["arms"] if not plan["arm_specs"][aid].get("reused_from")]
    n_cases = len(plan["cases"])
    repeats = plan["repeat_count"]
    infer_calls = n_cases * len(unique_arms) * repeats
    rubric_cases = sum(
        1 for c in plan["cases"]
        if (c.get("comparison") or {}).get("mode") == "rubric" or (c.get("rubric") and not (c.get("rules") or {}).get("json_valid"))
    )
    max_judge_calls = (rubric_cases * len(unique_arms) * repeats) if plan.get("judge_enabled") else 0
    est = None
    if median_infer_sec is not None:
        est = infer_calls * median_infer_sec + max_judge_calls * (median_judge_sec or median_infer_sec)
    return {
        "unique_arms": len(unique_arms),
        "infer_calls": infer_calls,
        "max_judge_calls": max_judge_calls,
        "est_seconds": round(est, 1) if est is not None else None,
    }


def build_snapshot(plan, profile, dataset, target_meta, judge_meta=None, blind_map=None):
    snap = {
        "schema_version": td.SCHEMA_VERSION,
        "id": f"snap-{uuid.uuid4().hex[:12]}",
        "created_at": int(time.time()),
        "scorer_version": ts.SCORER_VERSION,
        "profile_snapshot": {
            "id": profile.get("id"),
            "name": profile.get("name"),
            "version": profile.get("version"),
            "system_prompt": profile.get("system_prompt", ""),
            "few_shots": deepcopy(profile.get("few_shots") or []),
            "params": deepcopy(profile.get("params") or {}),
        },
        "dataset_snapshot": deepcopy(dataset),
        "plan": deepcopy(plan),
        "target_meta": deepcopy(target_meta),
        "judge_meta": deepcopy(judge_meta) if judge_meta else None,
        "blind_map": deepcopy(blind_map) if blind_map else {},
        "env": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
    }
    snap["digest"] = td.sha256_json(snap)
    return snap


def _needs_judge(case, plan):
    if not plan.get("judge_enabled"):
        return False
    mode = (case.get("comparison") or {}).get("mode") or "rules_only"
    return mode == "rubric" or bool(case.get("rubric"))


def run_experiment(plan, snapshot, target_row, judge_row=None,
                   stop=lambda: False, progress=lambda _: None,
                   on_observation=lambda _: None, before_first_test_request=lambda: None,
                   run_id=None, timeout=180):
    rid = run_id or f"run-{uuid.uuid4().hex[:12]}"
    cases = plan["cases"]
    td.validate_case_ids(cases)
    arms = plan["arms"]
    arm_specs = plan["arm_specs"]
    repeats = plan["repeat_count"]
    seeds = plan["seeds"]
    policy = plan.get("scoring_policy") or {}

    check_local_model(target_row)
    if judge_row is not None:
        check_local_model(judge_row)

    unique_arms = [aid for aid in arms if not arm_specs[aid].get("reused_from")]
    observations = []
    obs_index = {}
    status = "completed"
    abort_reason = ""
    test_exposed = False
    param_summary = {}

    def _fill_not_run():
        for r in range(repeats):
            for c in cases:
                for aid in arms:
                    if (c["id"], r, aid) not in obs_index:
                        nr = {
                            "run_id": rid, "case_id": c["id"], "split": c.get("split", "dev"),
                            "title": c.get("title", c["id"]), "prompt": c["prompt"],
                            "repeat_index": r, "arm_id": aid, "attempt": 1,
                            "status": "not_run", "text": "", "thinking": "", "error": "",
                            "truncated": False, "seconds": None,
                            "rule_score": None, "rule_details": [], "hard_pass": False,
                            "failed_required": [], "content_score": None, "field_stats": None,
                            "field_errors": [], "judge_score": None, "judge_reason": "",
                            "judge_error": "", "machine_score": None, "task_pass": None,
                        }
                        observations.append(nr)
                        obs_index[(c["id"], r, aid)] = nr

    try:
        # Phase 1..K: Phase-batched inference (arm-batched within each repeat, rotating start arm across repeats)
        for r in range(repeats):
            rotated = unique_arms[r % len(unique_arms):] + unique_arms[:r % len(unique_arms)]
            seed = seeds[r]
            for arm_pos, aid in enumerate(rotated, 1):
                spec = arm_specs[aid]
                for c_idx, c in enumerate(cases, 1):
                    if stop():
                        status = "cancelled"
                        raise StopIteration()
                    if plan["split"] == "test" and not test_exposed:
                        before_first_test_request()
                        test_exposed = True
                    progress(f"重复 {r + 1}/{repeats} · 阶段 {arm_pos}/{len(rotated)}（{aid}组）· 第 {c_idx}/{len(cases)} 题")
                    req_params = dict(spec["params"])
                    req_params["seed"] = seed
                    msgs = _arm_messages(spec, c["prompt"])
                    resp = chat_once(target_row, msgs, req_params, timeout=timeout)
                    for pk, pev in (resp.get("param_evidence") or {}).items():
                        param_summary.setdefault(aid, {})[pk] = pev
                    raw_obs = {
                        "run_id": rid, "case_id": c["id"], "split": c.get("split", "dev"),
                        "title": c.get("title", c["id"]), "prompt": c["prompt"],
                        "repeat_index": r, "arm_id": aid, "attempt": 1, "status": "done",
                        "text": resp["text"], "thinking": resp["thinking"],
                        "finish_reason": resp["finish_reason"], "truncated": resp["truncated"],
                        "error": resp["error"], "seconds": resp["seconds"],
                        "request": resp["request"], "param_evidence": resp["param_evidence"],
                        "judge_score": None, "judge_reason": "", "judge_error": "",
                    }
                    ev = ts.evaluate_observation(raw_obs, c, policy)
                    observations.append(ev)
                    obs_index[(c["id"], r, aid)] = ev
                    on_observation(ev)

                    # Propagate to any deduplicated arms reusing this arm
                    for dup_aid in arms:
                        if arm_specs[dup_aid].get("reused_from") == aid:
                            dup_obs = deepcopy(ev)
                            dup_obs["arm_id"] = dup_aid
                            dup_obs["reused_from"] = aid
                            observations.append(dup_obs)
                            obs_index[(c["id"], r, dup_aid)] = dup_obs
                            on_observation(dup_obs)

        # Final Phase: Batch all LLM-as-a-Judge calls at the end (0 VRAM thrashing)
        if judge_row is not None:
            judge_targets = [
                (obs, next(c for c in cases if c["id"] == obs["case_id"]))
                for obs in observations
                if not obs.get("reused_from") and not obs.get("error") and obs.get("status") == "done"
                and _needs_judge(next(c for c in cases if c["id"] == obs["case_id"]), plan)
            ]
            for j_idx, (obs, c) in enumerate(judge_targets, 1):
                if stop():
                    status = "cancelled"
                    raise StopIteration()
                progress(f"裁判阶段 · 第 {j_idx}/{len(judge_targets)} 条")
                j_msgs = ts.build_judge_messages(c, obs["text"])
                j_max = 2048 if any(k in judge_row.target.lower() for k in ("qwen3", "deepseek-r1", "qwq", "-r1", "r1:", "thinking")) else 1024
                j_resp = chat_once(judge_row, j_msgs, {"temperature": 0.0, "max_tokens": j_max, "seed": 42}, timeout=timeout)
                obs["judge_seconds"] = j_resp["seconds"]
                obs["judge_request"] = j_resp["request"]
                if j_resp["error"]:
                    obs["judge_score"] = None
                    obs["judge_error"] = f"judge_{j_resp['error']}"
                else:
                    sc, reason, jerr = ts.parse_judge_reply(j_resp["text"], j_resp["thinking"])
                    obs["judge_score"] = sc
                    obs["judge_reason"] = reason
                    obs["judge_error"] = jerr
                updated = ts.evaluate_observation(obs, c, policy)
                obs.update(updated)
                on_observation(obs)
                for dup_aid in arms:
                    if arm_specs[dup_aid].get("reused_from") == obs["arm_id"]:
                        dup = obs_index.get((obs["case_id"], obs["repeat_index"], dup_aid))
                        if dup:
                            dup.update({k: obs[k] for k in ("judge_score", "judge_reason", "judge_error", "machine_score", "task_pass")})
                            on_observation(dup)

    except StopIteration:
        _fill_not_run()
    except FatalBackendError as exc:
        status = "aborted"
        abort_reason = str(exc)
        _fill_not_run()

    summary = ts.summarize_run(plan, observations, [], parallel_weight=False, run_status=status)
    if status == "completed" and any(a.get("pending", 0) > 0 for a in summary["arms"].values()):
        status = "awaiting_review"
    return {
        "id": rid,
        "status": status,
        "abort_reason": abort_reason,
        "observations": observations,
        "param_evidence": param_summary,
        "summary": summary,
    }


def rescore_offline(snapshot, observations, reviews, parallel_weight=False, run_status="completed", is_retest=False):
    plan = snapshot["plan"]
    td.validate_case_ids(plan["cases"])
    case_map = {c["id"]: c for c in plan["cases"]}
    policy = plan.get("scoring_policy") or {}
    rescored = []
    for obs in observations:
        if obs.get("status") == "not_run":
            rescored.append(deepcopy(obs))
            continue
        c = case_map.get(obs["case_id"])
        rescored.append(ts.evaluate_observation(obs, c, policy) if c else deepcopy(obs))
    summary = ts.summarize_run(plan, rescored, reviews, parallel_weight=parallel_weight,
                               run_status=run_status, is_retest=is_retest)
    return {"observations": rescored, "summary": summary}


def compare_replay_env(snapshot, current_meta):
    old = snapshot.get("target_meta") or {}
    diffs = []
    checks = [
        ("backend", "后端"),
        ("model", "模型名"),
        ("digest", "模型摘要(digest)"),
        ("quantization", "量化规格"),
        ("template", "聊天模板(template)"),
        ("num_ctx", "上下文窗口"),
    ]
    for key, label in checks:
        a = old.get(key, "unknown")
        b = current_meta.get(key, "unknown")
        if a != b:
            diffs.append(f"{label}不一致：原 {a} → 现 {b}")
    if snapshot.get("scorer_version") != ts.SCORER_VERSION:
        diffs.append(f"评分器版本不一致：原 {snapshot.get('scorer_version')} → 现 {ts.SCORER_VERSION}")
    return diffs


# ---------------------------------------------------------------------------
# Phase 3: Materialization (Ollama / Bundle) & Post-Delivery Regression
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"^[a-z0-9._-]+(?:/[a-z0-9._-]+)?(?::[a-z0-9._-]+)?$")


def normalize_ollama_tag(name):
    raw = (name or "").strip().lower()
    if raw.startswith("library/"):
        raw = raw[len("library/"):]
    if not raw or len(raw) > 128 or not _TAG_RE.fullmatch(raw):
        raise ValueError(f"非法的 Ollama 模型标签：{name}")
    if ":" not in raw:
        raw += ":latest"
    return raw


def suggest_ollama_tag(base_model, profile_name, version):
    stem = re.sub(r"[^a-z0-9._-]+", "-", (base_model or "model").lower().split(":")[0]).strip("-")[:28] or "model"
    slug = re.sub(r"[^a-z0-9._-]+", "-", (profile_name or "tuned").lower()).strip("-")[:24] or "tuned"
    return normalize_ollama_tag(f"{stem}-{slug}:v{max(1, int(version or 1))}")


def render_system_with_few_shots(system_prompt, few_shots, mode="native_messages"):
    if mode not in FEW_SHOT_MODES:
        raise ValueError(f"不支持的少样本固化模式：{mode}")
    sys_text = (system_prompt or "").strip()
    shots = [
        {"user": str(fs["user"]), "assistant": str(fs.get("assistant", ""))}
        for fs in (few_shots or [])
        if isinstance(fs, dict) and str(fs.get("user", "")).strip()
    ]
    if mode == "system_only":
        return sys_text, []
    if mode == "fold_to_system":
        if shots:
            blocks = [f"示例 {i}：\n用户：{fs['user']}\n助手：{fs['assistant']}" for i, fs in enumerate(shots, 1)]
            appendix = "\n\n【参考示例】\n" + "\n\n".join(blocks)
            sys_text = (sys_text + appendix).strip()
        return sys_text, []
    return sys_text, shots


def _modelfile_quote(text, label):
    if '"""' in text or "\x00" in text or text.startswith('"') or text.endswith('"'):
        raise ValueError(f"{label} 包含三引号 \"\"\"、首尾引号或空字符，无法无损写入 Modelfile，请修改后重试")
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return f'"""{text}"""'


def build_modelfile(base_model, profile, few_shot_mode="native_messages"):
    base = normalize_ollama_tag(base_model)
    sys_text, shots = render_system_with_few_shots(
        profile.get("system_prompt") or "", profile.get("few_shots") or [], few_shot_mode
    )
    lines = [f"FROM {base}"]
    if sys_text:
        lines.append("SYSTEM " + _modelfile_quote(sys_text, "系统指令"))
    params = profile.get("params") or {}
    for key in BAKED_PARAM_KEYS:
        val = params.get(key)
        if val is not None:
            lines.append(f"PARAMETER {key} {val}")
    for idx, fs in enumerate(shots, 1):
        lines.append("MESSAGE user " + _modelfile_quote(fs["user"], f"示例 {idx} 用户输入"))
        lines.append("MESSAGE assistant " + _modelfile_quote(fs["assistant"], f"示例 {idx} 助手回复"))
    return "\n".join(lines) + "\n"


def create_ollama_model(base_row, target_tag, profile, few_shot_mode="native_messages", allow_overwrite_digest=None):
    if base_row.backend != OLLAMA:
        raise ValueError("仅支持向 Ollama 后端派生本地标签")
    check_local_model(base_row)
    base_norm = normalize_ollama_tag(base_row.key)
    target_norm = normalize_ollama_tag(target_tag)
    if target_norm == base_norm:
        raise ValueError("禁止覆盖原始基座模型标签，请使用新的派生标签名")

    # Pre-submit tag check
    status_t, tags_data, err_t = _http_json(OLLAMA, base_row.port, "/api/tags", timeout=10)
    if err_t or not 200 <= status_t < 300:
        raise RuntimeError(f"无法读取 Ollama 模型列表：{err_t or status_t}")
    existing_map = {normalize_ollama_tag(m["name"]): m.get("digest", "") for m in (tags_data.get("models") or []) if m.get("name")}
    if target_norm in existing_map:
        cur_digest = existing_map[target_norm]
        if allow_overwrite_digest is None:
            raise ValueError(f"目标标签 {target_norm} 已存在（摘要 {cur_digest[:16]}），需显式二次确认覆盖")
        if cur_digest != allow_overwrite_digest:
            raise ValueError(f"目标标签 {target_norm} 在提交前已发生变化，已中止创建")

    # Build & validate lossless Modelfile upfront
    modelfile = build_modelfile(base_row.key, profile, few_shot_mode=few_shot_mode)
    sys_text, shots = render_system_with_few_shots(
        profile.get("system_prompt") or "", profile.get("few_shots") or [], few_shot_mode
    )
    baked_params = {k: profile["params"][k] for k in BAKED_PARAM_KEYS if k in (profile.get("params") or {}) and profile["params"][k] is not None}
    messages = []
    for fs in shots:
        messages.append({"role": "user", "content": fs["user"]})
        messages.append({"role": "assistant", "content": fs["assistant"]})

    payload = {
        "model": target_norm,
        "from": base_row.key,
        "system": sys_text,
        "parameters": baked_params,
        "stream": False,
    }
    if messages:
        payload["messages"] = messages

    used_fallback = False
    status_c, data_c, err_c = _http_json(OLLAMA, base_row.port, "/api/create", payload, timeout=180)
    if err_c:
        raise RuntimeError(f"Ollama 派生请求失败：{err_c}")
    if status_c == 400 and isinstance(data_c, dict) and "modelfile" in str(data_c.get("error", "")).lower():
        used_fallback = True
        legacy_payload = {"name": target_norm, "modelfile": modelfile, "stream": False}
        status_c, data_c, err_c = _http_json(OLLAMA, base_row.port, "/api/create", legacy_payload, timeout=180)
        if err_c:
            raise RuntimeError(f"Ollama 旧版回退请求失败：{err_c}")
    if not 200 <= status_c < 300 or (isinstance(data_c, dict) and data_c.get("error")):
        raise RuntimeError(f"Ollama 派生失败 (HTTP {status_c})：{str(data_c)[:160]}")

    # Post-create verification via /api/tags & /api/show
    st_v, tags_v, _ = _http_json(OLLAMA, base_row.port, "/api/tags", timeout=10)
    new_digest = ""
    if 200 <= st_v < 300 and isinstance(tags_v, dict):
        for m in tags_v.get("models") or []:
            if m.get("name") and normalize_ollama_tag(m["name"]) == target_norm:
                new_digest = m.get("digest", "")
                break
    mismatches = []
    if not new_digest and not any(
        m.get("name") and normalize_ollama_tag(m["name"]) == target_norm
        for m in ((tags_v or {}).get("models") or [])
    ):
        mismatches.append("创建后在 /api/tags 中未找到新标签")

    st_s, show_v, _ = _http_json(OLLAMA, base_row.port, "/api/show", {"model": target_norm}, timeout=15)
    verified_cfg = {}
    if 200 <= st_s < 300 and isinstance(show_v, dict):
        verified_cfg = {"system": show_v.get("system", ""), "parameters": show_v.get("parameters", "")}
        if sys_text and td.normalize_text(show_v.get("system", "")) != td.normalize_text(sys_text):
            mismatches.append("派生模型 /api/show 中的 system 指令与预期不一致")
    return {
        "tag": target_norm,
        "digest": new_digest or "unknown",
        "modelfile": modelfile,
        "used_fallback": used_fallback,
        "verified_config": verified_cfg,
        "config_mismatches": mismatches,
    }


def _file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_bundle(dest_parent, profile, base_meta, few_shot_mode="native_messages", include_dev_cases=True):
    parent = Path(dest_parent).resolve()
    if not parent.is_dir():
        raise ValueError("导出父目录不存在")
    slug = re.sub(r"[^a-z0-9_-]+", "-", (profile.get("name") or "profile").lower()).strip("-")[:32] or "profile"
    ver = max(1, int(profile.get("version") or 1))
    folder_name = f"ModelDock-profile-{slug}-v{ver}"
    if ".." in folder_name or "/" in folder_name or "\\" in folder_name:
        raise ValueError("非法导出目录名")
    target = parent / folder_name
    if target.exists():
        raise FileExistsError(f"目标目录已存在，拒绝覆盖：{target}")
    target.mkdir(parents=False, exist_ok=False)

    sys_text, shots = render_system_with_few_shots(
        profile.get("system_prompt") or "", profile.get("few_shots") or [], few_shot_mode
    )
    safe_profile = deepcopy(profile)
    # Strip held-out test cases unconditionally
    if include_dev_cases:
        safe_profile["cases"] = [c for c in (safe_profile.get("cases") or []) if (c.get("split") or "dev") == "dev"]
    else:
        safe_profile["cases"] = []

    params = profile.get("params") or {}
    llama_args = [
        "# llama-server 建议参数（仅包含固化模型参数，不含评测用 seed/max_tokens）",
        f"--ctx-size {params.get('num_ctx', 4096)}",
        f"--temp {params.get('temperature', 0.3)}",
        f"--top-p {params.get('top_p', 0.9)}",
        f"--repeat-penalty {params.get('repeat_penalty', 1.1)}",
        "# 系统指令与少样本需由客户端加载 system_prompt.txt 与 few_shot.json 组装发送",
    ]
    readme = (
        f"ModelDock 领域配置包 · {profile.get('name')} v{ver}\n"
        f"基座：{base_meta.get('backend', '')} / {base_meta.get('model', '')}\n"
        f"少样本模式：{few_shot_mode}\n\n"
        "1. LM Studio：新建 Preset，粘贴 system_prompt.txt 至 System Prompt，按需填入温度/top_p/repeat_penalty。\n"
        "2. llama.cpp：参考 llama-server-args.txt 启动 llama-server，并在客户端加载 system_prompt.txt 与 few_shot.json。\n"
        "3. 未固化参数：seed 与 max_tokens 仅用于评测控制，未固化进客户端默认设置。\n"
        "4. 验证：启动目标服务后，在 ModelDock 能力优化 -> 固化交付页连接目标并执行交付回归。\n"
    )

    files = {
        "profile.json": json.dumps(safe_profile, ensure_ascii=False, indent=2),
        "system_prompt.txt": sys_text,
        "few_shot.json": json.dumps(shots, ensure_ascii=False, indent=2),
        "llama-server-args.txt": "\n".join(llama_args) + "\n",
        "README.txt": readme,
    }
    file_hashes = {}
    for fname, content in files.items():
        fpath = target / fname
        fpath.write_text(content, encoding="utf-8")
        file_hashes[fname] = _file_sha256(fpath)

    manifest = {
        "schema_version": td.SCHEMA_VERSION,
        "profile_id": profile.get("id"),
        "profile_name": profile.get("name"),
        "profile_version": ver,
        "base_meta": base_meta,
        "few_shot_mode": few_shot_mode,
        "baked_params": {k: params.get(k) for k in BAKED_PARAM_KEYS},
        "unbaked_control_params": ["max_tokens", "seed"],
        "requires_client_assembly": True,
        "files": file_hashes,
        "exported_at": int(time.time()),
    }
    (target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


_REQUIRED_BUNDLE_FILES = ("profile.json", "system_prompt.txt", "few_shot.json", "llama-server-args.txt", "README.txt")


def verify_bundle_manifest(bundle_dir):
    try:
        return _verify_bundle_manifest(bundle_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        return False, [f"无法校验交付包：{exc}"]


def _verify_bundle_manifest(bundle_dir):
    folder = Path(bundle_dir).resolve()
    mpath = folder / "manifest.json"
    if not mpath.is_file():
        return False, ["缺少 manifest.json"]
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, [f"无法读取 manifest.json：{exc}"]
    if not isinstance(manifest, dict):
        return False, ["manifest.json 根节点必须是对象"]
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return False, ["manifest.json 缺少有效文件摘要列表"]
    errors = []
    for req in _REQUIRED_BUNDLE_FILES:
        if req not in files:
            errors.append(f"manifest.json 缺少必需文件项：{req}")
    for fname, expected_hash in files.items():
        if not isinstance(fname, str) or "/" in fname or "\\" in fname or ".." in fname or Path(fname).is_absolute():
            errors.append(f"非法清单文件名（疑似路径穿越）：{fname}")
            continue
        fpath = (folder / fname).resolve()
        if fpath.parent != folder:
            errors.append(f"文件路径越界：{fname}")
            continue
        if not fpath.is_file():
            errors.append(f"缺少文件：{fname}")
            continue
        if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            errors.append(f"文件摘要格式错误：{fname}")
            continue
        actual = _file_sha256(fpath)
        if actual != expected_hash:
            errors.append(f"文件摘要不匹配（已被修改）：{fname}")
    return len(errors) == 0, errors


def run_regression(base_row, delivered_row, profile, regression_cases, delivery_kind="ollama",
                   bundle_dir=None, config_mismatches=(), max_drop_pp=2.0, min_coverage=0.95,
                   repeat_count=1, seeds=None, judge_row=None, stop=lambda: False, progress=lambda _: None, timeout=180):
    cases = [td.validate_case(c) for c in (regression_cases or [])]
    td.validate_case_ids(cases)
    if not cases:
        raise ValueError("回归题集不能为空")
    bundle_baked_params = None
    if delivery_kind == "bundle":
        if not bundle_dir:
            return {"verdict": {"code": "unverified", "label": "未验证", "reasons": ["未提供已导出配置包目录"]}}
        ok_m, m_errs = verify_bundle_manifest(bundle_dir)
        if not ok_m:
            return {"verdict": {"code": "regression_failed", "label": "回归失败", "reasons": ["配置包清单校验失败"] + m_errs}}
        bundle_sys = (Path(bundle_dir) / "system_prompt.txt").read_text(encoding="utf-8")
        bundle_shots = json.loads((Path(bundle_dir) / "few_shot.json").read_text(encoding="utf-8"))
        manifest = json.loads((Path(bundle_dir) / "manifest.json").read_text(encoding="utf-8"))
        bundle_baked_params = manifest.get("baked_params") or {}
    else:
        bundle_sys, bundle_shots = "", []

    try:
        check_local_model(base_row)
        check_local_model(delivered_row)
        if judge_row is not None:
            check_local_model(judge_row)
    except Exception as exc:
        return {"verdict": {"code": "unverified", "label": "未验证", "reasons": [str(exc)]}}

    repeats = max(1, int(repeat_count))
    seed_list = list(seeds[:repeats]) if seeds else [42 + i for i in range(repeats)]
    params = dict(profile.get("params") or td.DEFAULT_PARAMS)
    ref_spec = {
        "system_prompt": profile.get("system_prompt") or "",
        "few_shots": list(profile.get("few_shots") or []),
        "params": params,
    }
    ctrl_only = {"max_tokens": params.get("max_tokens", 512)}
    reg_policy = {"rubric_source": "judge" if judge_row else "human", "rubric_pass_line": 80}

    rid = f"reg-{uuid.uuid4().hex[:10]}"
    observations = []
    default_checks = []
    status = "completed"

    def _maybe_judge(ev, case_obj):
        if judge_row is None or ev.get("error"):
            return ev
        mode = (case_obj.get("comparison") or {}).get("mode") or "rules_only"
        if mode != "rubric" and not case_obj.get("rubric"):
            return ev
        j_msgs = ts.build_judge_messages(case_obj, ev["text"])
        j_max = 2048 if any(k in judge_row.target.lower() for k in ("qwen3", "deepseek-r1", "qwq", "-r1", "r1:", "thinking")) else 1024
        j_resp = chat_once(judge_row, j_msgs, {"temperature": 0.0, "max_tokens": j_max, "seed": 42}, timeout=timeout)
        if j_resp["error"]:
            ev["judge_score"] = None
            ev["judge_error"] = f"judge_{j_resp['error']}"
        else:
            sc, reason, jerr = ts.parse_judge_reply(j_resp["text"], j_resp["thinking"])
            ev["judge_score"] = sc
            ev["judge_reason"] = reason
            ev["judge_error"] = jerr
        return ts.evaluate_observation(ev, case_obj, reg_policy)

    try:
        # Phase 1: Reference side (base + frozen Arm D)
        for r in range(repeats):
            seed = seed_list[r]
            for idx, c in enumerate(cases, 1):
                if stop():
                    status = "cancelled"
                    raise StopIteration()
                progress(f"回归参考侧 · 重复 {r + 1}/{repeats} · 第 {idx}/{len(cases)} 题")
                p_ref = {**params, "seed": seed}
                resp = chat_once(base_row, _arm_messages(ref_spec, c["prompt"]), p_ref, timeout=timeout)
                ev = ts.evaluate_observation({
                    "run_id": rid, "case_id": c["id"], "repeat_index": r, "arm_id": "A",
                    "text": resp["text"], "thinking": resp["thinking"], "error": resp["error"],
                    "truncated": resp["truncated"], "seconds": resp["seconds"], "status": "done",
                }, c, reg_policy)
                observations.append(ev)

        # Phase 2: Delivered side (controlled: NO re-injected prompt/few-shot/baked params for Ollama!)
        for r in range(repeats):
            seed = seed_list[r]
            for idx, c in enumerate(cases, 1):
                if stop():
                    status = "cancelled"
                    raise StopIteration()
                progress(f"回归交付侧 · 重复 {r + 1}/{repeats} · 第 {idx}/{len(cases)} 题")
                if delivery_kind == "ollama":
                    deliv_msgs = [{"role": "user", "content": c["prompt"]}]
                    deliv_params = {**ctrl_only, "seed": seed}
                else:
                    deliv_msgs = _arm_messages({"system_prompt": bundle_sys, "few_shots": bundle_shots}, c["prompt"])
                    deliv_params = {**(bundle_baked_params or {}), **ctrl_only, "seed": seed}
                resp = chat_once(delivered_row, deliv_msgs, deliv_params, timeout=timeout)
                ev = ts.evaluate_observation({
                    "run_id": rid, "case_id": c["id"], "repeat_index": r, "arm_id": "D",
                    "text": resp["text"], "thinking": resp["thinking"], "error": resp["error"],
                    "truncated": resp["truncated"], "seconds": resp["seconds"], "status": "done",
                }, c, reg_policy)
                observations.append(ev)

        # Phase 3: Default-call check on critical cases (no seed / max_tokens override)
        crit_cases = [c for c in cases if c.get("critical")]
        for idx, c in enumerate(crit_cases, 1):
            if stop():
                status = "cancelled"
                raise StopIteration()
            progress(f"回归默认调用检查 · 关键题 {idx}/{len(crit_cases)}")
            if delivery_kind == "ollama":
                d_msgs = [{"role": "user", "content": c["prompt"]}]
                d_params = {}
            else:
                d_msgs = _arm_messages({"system_prompt": bundle_sys, "few_shots": bundle_shots}, c["prompt"])
                d_params = dict(bundle_baked_params or {})
            resp = chat_once(delivered_row, d_msgs, d_params, timeout=timeout)
            ev = ts.evaluate_observation({
                "run_id": rid, "case_id": c["id"], "repeat_index": 0, "arm_id": "DEFAULT",
                "text": resp["text"], "thinking": resp["thinking"], "error": resp["error"],
                "truncated": resp["truncated"], "seconds": resp["seconds"], "status": "done",
            }, c, reg_policy)
            default_checks.append(ev)

        # Phase 4: Batch judge calls at the end if judge_row provided
        if judge_row is not None:
            case_map = {c["id"]: c for c in cases}
            observations = [_maybe_judge(o, case_map[o["case_id"]]) for o in observations]
            default_checks = [_maybe_judge(d, case_map[d["case_id"]]) for d in default_checks]
    except StopIteration:
        default_checks = []
    except FatalBackendError as exc:
        return {"verdict": {"code": "unverified", "label": "未验证", "reasons": [str(exc)]}}

    plan_stub = {
        "mode": "quick_ab", "purpose": "regression", "split": "dev",
        "cases": cases, "arms": ["A", "D"], "repeat_count": repeats,
        "scoring_policy": reg_policy, "acceptance_policy": {},
    }
    summary = ts.summarize_run(plan_stub, observations, [], run_status=status)
    ref_arm = summary["arms"]["A"]
    del_arm = summary["arms"]["D"]
    ad = summary["pairs"]["A_vs_D"]
    delta_pp = ad["pass_rate_delta_pp"]
    cov = ad["comparable_coverage"]

    # Regression verdict priority (spec §8.4): explicit failures -> insufficient_evidence -> passed
    fail_reasons = []
    if config_mismatches:
        fail_reasons.extend(list(config_mismatches))
    del_crit_fails = [
        o["case_id"] for o in observations
        if o["arm_id"] == "D" and next(c for c in cases if c["id"] == o["case_id"]).get("critical")
        and o.get("task_pass") is False
    ]
    if del_crit_fails:
        fail_reasons.append(f"受控回归关键题失败：{', '.join(sorted(set(del_crit_fails)))}")
    default_crit_fails = [d["case_id"] for d in default_checks if d.get("task_pass") is False]
    if default_crit_fails:
        fail_reasons.append(f"默认调用关键题失败：{', '.join(default_crit_fails)}")
    default_crit_pending = [d["case_id"] for d in default_checks if d.get("task_pass") is None]
    if delta_pp is not None and delta_pp < -float(max_drop_pp):
        fail_reasons.append(f"交付通过率下降 {abs(delta_pp):.1f} 个百分点（允许 ≤ {max_drop_pp:.1f}）")
    if (ref_arm["request_success_rate"] is not None and del_arm["request_success_rate"] is not None
            and del_arm["request_success_rate"] < ref_arm["request_success_rate"]):
        fail_reasons.append("交付侧请求成功率低于参考侧")

    if status != "completed":
        verdict = {"code": "unverified", "label": "未验证", "reasons": [f"回归状态为 {status}"]}
    elif fail_reasons:
        verdict = {"code": "regression_failed", "label": "回归失败", "reasons": fail_reasons}
    elif cov < float(min_coverage) * 100.0 or del_arm["pending"] > 0 or ref_arm["pending"] > 0 or default_crit_pending:
        verdict = {"code": "insufficient_evidence", "label": "证据不足", "reasons": [f"可比较覆盖率 {cov:.1f}% 低于 {min_coverage * 100:.1f}% 或存在待裁判/待复核题"]}
    else:
        verdict = {"code": "regression_passed", "label": "回归通过", "reasons": [f"参考 {ref_arm['full_pass_rate']:.1f}% → 交付 {del_arm['full_pass_rate']:.1f}%（差值 {delta_pp:+.1f} pp）"]}

    return {
        "id": rid,
        "delivery_kind": delivery_kind,
        "scope_note": "指定客户端配置下验证" if delivery_kind == "bundle" else "Ollama 派生标签裸调用验证",
        "reference_pass_rate": ref_arm["full_pass_rate"],
        "delivered_pass_rate": del_arm["full_pass_rate"],
        "pass_rate_delta_pp": delta_pp,
        "coverage": cov,
        "default_checks": default_checks,
        "observations": observations,
        "summary": summary,
        "verdict": verdict,
    }

