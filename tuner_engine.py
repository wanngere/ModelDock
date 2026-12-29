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


def check_local_model(row):
    client = Client(row.backend, row.port)
    if row.state not in ("loaded", "single") or row.kind != "llm":
        raise FatalBackendError("请选择已加载的本地对话模型")
    live_rows = client.models()
    if row not in live_rows:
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
                j_resp = chat_once(judge_row, j_msgs, {"temperature": 0.0, "max_tokens": 256, "seed": 42}, timeout=timeout)
                if j_resp["error"]:
                    obs["judge_score"] = None
                    obs["judge_error"] = f"judge_{j_resp['error']}"
                else:
                    sc, reason, jerr = ts.parse_judge_reply(j_resp["raw"] or j_resp["text"], j_resp["thinking"])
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
