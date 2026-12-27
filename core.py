"""ModelDock local adapters. No external Python dependencies."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile

MB = 1024**2
HOME = Path.home()
STORE = Path(os.getenv("OLLAMA_MODELS") or HOME / ".ollama/models")
ROOTS = {"Ollama": STORE / "blobs", "LM Studio": HOME / ".lmstudio/models",
         "Hugging Face": Path(os.getenv("HF_HUB_CACHE") or
         Path(os.getenv("HF_HOME") or HOME / ".cache/huggingface") / "hub"),
         "ComfyUI": HOME / "ComfyUI/models"}


def api(path, payload=None):
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=5 if payload is None else 180)
    try:
        conn.request("GET" if payload is None else "POST", "/api/" + path,
                     None if payload is None else json.dumps(payload), {"Content-Type": "application/json"})
        r = conn.getresponse()
        raw = r.read()
        if r.status != 200:
            raise RuntimeError(f"Ollama HTTP {r.status}  " + raw.decode(errors="replace")[:350])
        return json.loads(raw)
    finally:
        conn.close()


def gpu():
    result = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total,memory.free",
        "--format=csv,noheader,nounits"], timeout=10, text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return [tuple(map(int, line.split(','))) for line in result.strip().splitlines()]


def diagnose():
    rows = [platform.platform(), f"应用目录可用空间  {shutil.disk_usage(HOME).free / MB / 1024:.1f} GiB"]
    try:
        for i, (total, free) in enumerate(gpu()):
            rows.append(f"GPU {i}    空闲 {free} / {total} MiB")
            if free < 512:
                rows.append("显存紧张，建议先停止闲置任务，再降低上下文长度复测。")
    except Exception as e:
        rows.append(f"无法读取 NVIDIA 显存。检查 nvidia-smi 或确认显卡类型。 {e}")
    try:
        rows.append("Ollama  " + api("version")["version"])
        tags = api("tags")["models"]
        rows.append(f"模型列表共 {len(tags)} 项")
        if not tags:
            rows.append("列表为空，请检查服务端 OLLAMA_MODELS 与模型目录。")
        running = api("ps")["models"]
        if not running:
            rows.append("无驻留模型。运行一次对话后再检查 GPU 分配。")
        for m in running:
            size = m.get("size", 0)
            v = m.get("size_vram")
            rows.append(m["name"] + ("   分配未知" if not size or v is None else
                        f"   显存占比 {v/size:.0%}   上下文 {m.get('context_length','未知')}"))
            if v == 0:
                rows.append("未分配显存。若期望 GPU 推理，请检查驱动及服务日志。")
            elif v and v < size:
                rows.append("部分加载在显存外。可降低上下文或改用较小量化版本。")
    except Exception as e:
        rows.append(f"接口检查未完成  {e}\n检查 Ollama 是否启动并监听本机 11434 端口。")
    return "\n".join(rows)


def schedule(goal, protected):
    cards = gpu()
    if len(cards) != 1:
        raise ValueError("本版自动规划仅支持单张 NVIDIA 显卡。")
    total, free = cards[0]
    if not 0 < goal <= total:
        raise ValueError(f"目标空闲显存应为 1 到 {total} MiB")
    candidates = sorted((m["size_vram"]//MB, m["name"]) for m in api("ps")["models"]
                        if m.get("size_vram", 0) >= MB and m["name"] not in protected)
    plan = []
    while goal > free and candidates:
        item = next((x for x in candidates if x[0] >= goal-free), candidates[-1])
        candidates.remove(item)
        plan.append(item)
        free += item[0]
    if free < goal:
        raise ValueError("可释放的模型显存不足。请降低目标或检查其他 GPU 应用。")
    return plan


def release(goal, protected, approved):
    import time
    notes = []
    for size, name in approved:
        if gpu()[0][1] >= goal:
            break
        if (size, name) not in schedule(goal, protected):
            return "\n".join(notes + ["显存或模型状态已变，请重新规划。"])
        api("generate", {"model": name, "keep_alive": 0, "stream": False})
        notes.append(f"已请求卸载  {name}")
        time.sleep(1)
    free = gpu()[0][1]
    return "\n".join(notes + [f"实测空闲 {free} MiB", "已达标" if free >= goal else "未达标，请稍后复测。"])


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4*MB), b""):
            h.update(block)
    return h.hexdigest()


def inventory(extra=None, deep=False):
    roots = dict(ROOTS)
    if extra:
        roots["自定义"] = Path(extra)
    seen, groups, lines = set(), {}, []
    for source, root in roots.items():
        if not root.is_dir():
            lines.append(f"{source}  未找到默认目录  {root}")
            continue
        for p in root.rglob("*"):
            try:
                if not p.is_file():
                    continue
                s = p.stat()
                if p.suffix.lower() not in (".gguf",".safetensors",".onnx",".bin",".ckpt",".pt",".pth") and not (
                        s.st_size >= MB and re.fullmatch(r"(sha256-)?[0-9a-f]{40,64}", p.name)):
                    continue
                key = (s.st_dev, s.st_ino) if s.st_ino else p.resolve()
                if key in seen:
                    continue
                seen.add(key)
                groups.setdefault(s.st_size, []).append(p)
                lines.append(f"{source}   {s.st_size/MB:.1f} MiB   {p}")
            except OSError as e:
                lines.append(str(e))
    info = [f"共 {len(seen)} 个文件，按物理文件去重"]
    for paths in groups.values():
        if len(paths) > 1:
            by_hash = {}
            for p in paths:
                by_hash.setdefault(sha(p) if deep else "", []).append(str(p))
            for group in by_hash.values():
                if len(group) > 1:
                    info.append(("内容重复" if deep else "同大小候选") + "\n" + "\n".join(group))
    return "\n".join(info + [""] + lines)


def assets(root, model=None, verify=False):
    base = root / "manifests"
    files = {}
    names = []
    for p in base.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(base)
        parts = list(rel.parts)
        if len(parts) < 3:
            continue
        if parts[0] == "registry.ollama.ai":
            parts.pop(0)
        if parts[0] == "library":
            parts.pop(0)
        name = "/".join(parts[:-1]) + ":" + parts[-1]
        if model and name != model:
            continue
        names.append(name)
        doc = json.loads(p.read_bytes())
        if not doc["layers"]:
            raise ValueError("无本地层  " + name)
        files[p] = sha(p)
        for layer in [doc["config"], *doc["layers"]]:
            digest = layer["digest"]
            if not re.fullmatch("sha256:[0-9a-f]{64}", digest):
                raise ValueError("无效摘要  " + name)
            blob = root / "blobs" / digest.replace(":", "-")
            if blob not in files:
                if blob.stat().st_size != layer["size"] or (verify and sha(blob) != digest[7:]):
                    raise ValueError("大小或内容校验失败  " + str(blob))
                files[blob] = digest[7:]
    if not names:
        raise ValueError("找不到本地模型清单，请检查模型标签及目录  " + str(root))
    return names, files


def local(model):
    if not model or "cloud" in model.lower():
        raise ValueError("请选择已下载的本地对话模型。")
    assets(STORE, model)
    info = api("show", {"model": model})
    if info.get("remote_host") or info.get("remote_model"):
        raise ValueError("不对远程模型发起测试。")


def offline(model, infer=False):
    _, files = assets(STORE, model, True)
    result = f"{model}   已核验 {len(files)} 个清单及数据文件\n本地层大小与 SHA-256 一致。"
    if infer:
        local(model)
        r = api("generate", {"model":model, "prompt":"Answer OK", "stream":False,
                             "options":{"num_predict":64}})
        if not r.get("response","").strip():
            raise ValueError("未获得正文。请检查模型类型、思考模式与生成长度。")
        result += "\n本机推理已返回正文。"
    return result + "\n网络隔离由用户控制。此结果不证明后台无外联，也不覆盖其他应用依赖。"


def agent(model):
    local(model)
    base = {"model":model, "stream":False,"options":{"temperature":0,"num_predict":512}}
    schema = {"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}
    tests = [("结构化输出", "Return JSON with n set to 17.", {"format":schema}),
             ("工具调用", "Call record_number once with n=17.", {"tools":[{"type":"function",
             "function":{"name":"record_number","description":"Record an integer","parameters":schema}}]})]
    rows = []
    for title, prompt, params in tests:
        try:
            msg = api("chat", dict(base, messages=[{"role":"user","content":prompt}], **params))["message"]
            if "tools" in params:
                calls = msg.get("tool_calls", [])
                ok = len(calls)==1 and calls[0]["function"]["name"]=="record_number" and calls[0]["function"]["arguments"]=={"n":17}
            else:
                ok = json.loads(msg["content"]) == {"n":17}
            rows.append(title + ("   通过" if ok else "   未返回预期结果"))
        except Exception as e:
            rows.append(f"{title}   测试失败  {e}")
    return "\n".join(rows + ["仅测试 Ollama 原生接口。模拟工具不会执行。"])


def transfer(source, parent, restore, approved=None):
    source, parent = Path(source).resolve(), Path(parent).resolve()
    dest = parent / ("restored-models" if restore else "ModelDock-backup")
    if dest.exists() or parent.is_relative_to(source):
        raise ValueError("请选择源目录以外的位置，目标子目录必须不存在。")
    names, files = assets(source)
    if any(p.resolve()!=p for p in files):
        raise ValueError("为避免跨目录复制，迁移不支持链接文件。")
    size = sum(p.stat().st_size for p in files)
    if shutil.disk_usage(parent).free < size:
        raise ValueError("目标空间不足。")
    if approved is None:
        return (names, files, dest, size)
    if approved != (names, files, dest, size):
        raise ValueError("源目录已变化，请重新生成计划。")
    temp = Path(tempfile.mkdtemp(dir=parent))
    try:
        for p, digest in files.items():
            target = temp / p.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
            if sha(target) != digest:
                raise ValueError("校验失败  " + str(p))
        if not restore:
            try:
                version = api("version")["version"]
            except Exception:
                version = "unknown"
            (temp/"environment.json").write_text(json.dumps(dict(models=names, ollama=version,
                system=platform.system(), arch=platform.machine()), indent=2),encoding="utf8")
        if dest.exists():
            raise FileExistsError(dest)
        temp.rename(dest)
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    msg = f"已复制并校验 {len(files)} 个文件至\n{dest}"
    if restore:
        msg += "\n将 OLLAMA_MODELS 设为上述目录，完全退出并重新启动 Ollama。"
        meta = source / "environment.json"
        if meta.is_file() and meta.stat().st_size < 65536:
            try:
                msg += "\n源端 Ollama 版本  " + str(json.loads(meta.read_bytes())["ollama"])
            except Exception:
                msg += "\n版本记录不可读。"
    return msg
