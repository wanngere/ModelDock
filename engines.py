"""Loopback-only runtime clients and a common end-to-end benchmark."""
import http.client
import json
import os
import time
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor

OLLAMA, STUDIO, LLAMA = "Ollama", "LM Studio", "llama.cpp"
PORTS = {OLLAMA: 11434, STUDIO: 1234, LLAMA: 8080}
PROMPT = "List the numbers 1 to 100 in English words, separated by commas."


@dataclass(frozen=True)
class Model:
    backend: str
    port: int
    key: str
    state: str
    instance: str = ""
    kind: str = "llm"
    vram: int | None = field(default=None,compare=False)
    activity: str = ""

    @property
    def target(self):
        return self.instance or self.key


class Client:
    def __init__(self, backend, port, auth=True):
        self.auth = auth
        if backend not in PORTS or not 1 <= int(port) <= 65535:
            raise ValueError("请检查后端和端口号")
        self.backend, self.port = backend, int(port)

    def call(self, path, payload=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port,
                                          timeout=4 if payload is None else 180)
        headers = {"Content-Type": "application/json"}
        token = None if self.backend == OLLAMA else os.getenv("LM_API_TOKEN" if self.backend == STUDIO else "LLAMA_API_KEY")
        if token and self.auth:
            headers["Authorization"] = "Bearer " + token
        try:
            conn.request("GET" if payload is None else "POST", path,
                         None if payload is None else json.dumps(payload), headers)
            response = conn.getresponse()
            raw = response.read()
            if response.status == 401:
                raise RuntimeError("需要有效的 API 令牌，请检查环境变量")
            if not 200 <= response.status < 300:
                raise RuntimeError(f"HTTP {response.status}  {raw.decode(errors='replace')[:120]}")
            value = json.loads(raw or b"{}")
            if value.get("error") or value.get("success") is False:
                raise RuntimeError(str(value.get("error", "后端拒绝请求"))[:160])
            return value
        finally:
            conn.close()

    def models(self):
        b, p = self.backend, self.port
        rows = []
        if b == OLLAMA:
            tags = self.call("/api/tags")["models"]
            running = {m["name"]:m for m in self.call("/api/ps")["models"]}
            for item in tags:
                key = item["name"]
                if item.get("remote_model") or item.get("remote_host") or "cloud" in key.lower():
                    continue
                live=running.get(key,{})
                size=live.get("size_vram")
                rows.append(Model(b,p,key,"loaded" if key in running else "unloaded",
                    vram=size//1048576 if isinstance(size,int) else None,
                    activity=live.get("expires_at","")))
        elif b == STUDIO:
            for item in self.call("/api/v1/models")["models"]:
                instances = item["loaded_instances"]
                for instance in instances or [None]:
                    rows.append(Model(b,p,item["key"],"loaded" if instance else "unloaded",
                                      instance["id"] if instance else "",item.get("type","llm")))
        else:
            for item in self.call("/models")["data"]:
                status = item.get("status", {})
                state = status.get("value","single") if isinstance(status,dict) else status
                effective=(item.get("memory") or {}).get("effective") or {}
                devices=[d for d in effective.get("devices",[]) if d.get("kind")=="device"]
                size=sum(d.get(k,0) for d in devices for k in ("model","context","compute"))
                rows.append(Model(b,p,item["id"],state,vram=size//1048576 if size else None))
        return rows

    def perform(self, row, action, guard=None):
        if row not in self.models():
            raise ValueError("模型状态已变化，请刷新列表后重试。")
        if self.backend == OLLAMA:
            info = self.call("/api/show", {"model":row.key})
            if info.get("remote_host") or info.get("remote_model"):
                raise ValueError("不操作远程模型")
        if action == "bench":
            if row.state not in ("loaded","single") or row.kind != "llm":
                raise ValueError("请选择已加载的对话模型")
            return self.benchmark(row)
        if row.state == "single":
            raise ValueError("请用 --models-dir 启动 llama-server 路由模式")
        load = action == "load"
        if action not in ("load","unload") or row.state != ("unloaded" if load else "loaded"):
            raise ValueError("当前状态不支持此操作")
        if guard:
            guard()
        if self.backend == STUDIO:
            body = {"model":row.key} if load else {"instance_id":row.instance}
            self.call("/api/v1/models/"+action, body)
        elif self.backend == OLLAMA:
            self.call("/api/generate", {"model":row.key,"stream":False,
                                         "keep_alive":"10m" if load else 0})
        else:
            self.call("/models/"+action, {"model":row.key})
        deadline = time.monotonic()+45
        while True:
            rows = [r for r in self.models() if r.key == row.key]
            if load and any(r.state=="loaded" for r in rows):
                return "已确认模型加载"
            if not load and (any(r.state=="unloaded" for r in rows) or
                             (self.backend == STUDIO and all(r.instance!=row.instance for r in rows))):
                return "已确认实例卸载"
            if time.monotonic() >= deadline:
                raise TimeoutError("已发送请求，但状态尚未确认。请稍后刷新。")
            time.sleep(0.6)

    def benchmark(self, row):
        start = time.perf_counter()
        data = self.call("/v1/chat/completions", {
            "model": row.target, "stream": False, "temperature": 0, "max_tokens": 128,
            "messages": [{"role":"user","content":PROMPT}]})
        elapsed = time.perf_counter()-start
        count = (data.get("usage") or {}).get("completion_tokens")
        if not data.get("choices") or not isinstance(count,int) or count <= 0:
            raise ValueError("无有效回复或 completion_tokens，未写入记录。")
        return (int(time.time()),row.backend,row.port,row.key,row.target,count,elapsed)


def discover(ports):
    def query(pair):
        backend, port = pair
        try:
            rows = Client(backend,port).models()
            return rows, f"{backend}  ·  {len(rows)} 项"
        except ConnectionRefusedError:
            return [], f"{backend}  ·  未启动"
        except Exception as exc:
            return [], f"{backend}  ·  {str(exc)[:60]}"
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(query, ports.items()))
    return [row for batch,_ in results for row in batch], [s for _,s in results]
