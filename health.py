"""Local deployment checks. Never contact a remote host to test connectivity."""
from dataclasses import dataclass, field
import ipaddress
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import threading
import time

import psutil
import core
from engines import PORTS, OLLAMA, STUDIO, LLAMA, Client


def explain(exc):
    text=str(exc).lower()
    if isinstance(exc,ConnectionRefusedError):
        return "连接被拒绝。启动本机服务，核对监听端口。"
    if isinstance(exc,TimeoutError):
        return "响应超时。检查模型加载进度、并发请求与显存。"
    if "令牌" in text or "401" in text or "403" in text:
        return "鉴权失败。核对 LM_API_TOKEN 或 LLAMA_API_KEY，重启工作台。"
    if "out of memory" in text or "cuda malloc" in text or "allocate memory" in text:
        return "内存分配失败。卸载闲置模型、缩短上下文或换小量化。"
    if "404" in text or isinstance(exc,(KeyError,TypeError,ValueError)) and not isinstance(exc,CheckError):
        return "接口或数据格式不匹配。核对端口占用程序、后端版本和模型清单。"
    if isinstance(exc,FileNotFoundError):
        return "本地文件缺失。核对模型目录，从可信备份恢复。"
    if isinstance(exc,PermissionError):
        return "读取权限不足。检查模型目录与进程访问权限。"
    if isinstance(exc,CheckError):
        return str(exc)
    return f"{type(exc).__name__}。请检查服务日志和模型状态。"


class CheckError(ValueError):
    pass


def address(host):
    ip=ipaddress.ip_address(host.split("%")[0])
    return getattr(ip,"ipv4_mapped",None) or ip


def interfaces():
    stats=psutil.net_if_stats()
    active=[]
    records_by_name=psutil.net_if_addrs()
    if not records_by_name or not stats:
        raise CheckError("网卡状态未知")
    for name,records in records_by_name.items():
        for record in records:
            if record.family not in (socket.AF_INET,socket.AF_INET6):
                continue
            ip=address(record.address)
            if not ip.is_loopback and not ip.is_unspecified:
                if name not in stats:
                    raise CheckError("网卡状态未知")
                if stats[name].isup:
                    active.append(name)
                    break
    return active


def listeners(rows,port):
    return [c for c in rows if c.status=="LISTEN" and c.laddr.port==port and
            c.laddr.ip in ("127.0.0.1","0.0.0.0","::")]


def server_exe():
    if os.name=="nt" and os.getenv("LOCALAPPDATA"):
        exe=Path(os.environ["LOCALAPPDATA"])/"Programs/Ollama/ollama.exe"
        if exe.is_file():
            return exe


@dataclass
class Diagnosis:
    lines: list=field(default_factory=list)
    ports: dict=field(default_factory=dict)
    launch: bool=False

    def proposal(self):
        changes=[f"{k} → {v}" for k,v in self.ports.items()]
        if self.launch:
            changes.append(f"启动 {server_exe()} serve（仅本机，禁用云功能，退出工作台后仍运行）")
        return "\n".join(changes)


def port_numbers(raw):
    try:
        values={b:int(raw[b]) for b in PORTS}
        if len(set(values.values()))==3 and all(1<=v<=65535 for v in values.values()):
            return values
    except (ValueError,TypeError):
        pass


def diagnose(raw):
    result=Diagnosis()
    note=result.lines.append
    ports=port_numbers(raw)
    if not ports:
        note("【端口配置错误】三个端口须为互不重复的 1–65535 整数。可重置为默认值。")
        result.ports=PORTS.copy()
        return result
    try:
        rows=psutil.net_connections("tcp")
    except (psutil.Error,OSError):
        rows=None
        note("无法查看监听进程。已停用自动启动修复。")
    for name,port in ports.items():
        prefix=f"{name}   127.0.0.1:{port}"
        bound=listeners(rows or [],port)
        try:
            client=Client(name,port)
            models=client.models()
            resident=sum(m.state in ("loaded","single") for m in models)
            detail=f"本地模型 {len(models)} 项，驻留 {resident} 项"
            if not models:
                detail+="。检查模型目录与服务账号，确认本地模型已下载。"
            elif not resident:
                detail+="。请在模型中心加载。"
            note(f"【在线】{prefix}   {detail}")
            if name==OLLAMA:
                for item in client.call("/api/ps")["models"]:
                    size=item.get("size")
                    vram=item.get("size_vram")
                    if size and isinstance(vram,int):
                        hint="   部分或全部在显存外，检查驱动与上下文" if vram<size else ""
                        note(f"    {item['name']}   显存占比 {vram/size:.0%}{hint}")
        except Exception as exc:
            note(f"【待检查】{prefix}   {explain(exc)}")
            for sock in bound:
                if sock.pid:
                    try:
                        note(f"    监听进程 {psutil.Process(sock.pid).name()}  PID {sock.pid}")
                    except psutil.Error:
                        pass
            default=PORTS[name]
            if default not in ports.values() and isinstance(exc,(ConnectionRefusedError,TimeoutError)):
                try:
                    Client(name,default,auth=False).models()
                    result.ports[name]=default
                    note(f"    默认端口 {default} 的模型接口响应正常，建议修正工作台端口。")
                except Exception:
                    pass
            if (name==OLLAMA and port==default and isinstance(exc,ConnectionRefusedError)
                    and rows is not None and not bound and server_exe()):
                result.launch=True
                note("    检测到本地 Ollama 程序，服务未监听，可启动。")
        if any(c.laddr.ip in ("0.0.0.0","::") for c in bound):
            note("    监听所有地址。仅本机使用时建议绑定 127.0.0.1。")
    note("\n系统资源    "+platform.platform())
    try:
        free=shutil.disk_usage(core.HOME).free/2**30
        ram=psutil.virtual_memory().available/2**30
        note(f"用户盘可用 {free:.1f} GiB    可用内存 {ram:.1f} GiB")
        if free<5:
            note("用户盘不足 5 GiB。请预留解包空间或迁移模型。")
        if ram<2:
            note("可用内存不足 2 GiB。请关闭闲置任务。")
        for i,(total,available) in enumerate(core.gpu()):
            note(f"GPU {i}   空闲 {available} / {total} MiB"+("   显存紧张，建议缩短上下文。" if available<512 else ""))
    except Exception:
        note("资源采集不完整。请检查系统权限和 nvidia-smi，非 NVIDIA 设备可忽略显存项。")
    return result


def start_ollama():
    exe=server_exe()
    if not exe or listeners(psutil.net_connections("tcp"),PORTS[OLLAMA]):
        raise CheckError("程序或监听状态已改变，请重新诊断。")
    env=dict(os.environ,OLLAMA_HOST="127.0.0.1:11434",OLLAMA_NO_CLOUD="1")
    proc=subprocess.Popen([str(exe),"serve"],cwd=exe.parent,env=env,
                          stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                          creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    for _ in range(20):
        if proc.poll() is not None:
            raise CheckError("Ollama 已退出，请检查服务日志。")
        try:
            Client(OLLAMA,11434).models()
            return
        except ConnectionRefusedError:
            time.sleep(.4)
    raise CheckError("已请求启动，服务尚未就绪。请稍后复检。")


@dataclass
class Evidence:
    samples: int=0
    observed: int=0
    links: set=field(default_factory=set)
    adapters: set=field(default_factory=set)
    gaps: set=field(default_factory=set)

    def sample(self,port):
        self.samples+=1
        try:
            self.adapters.update(interfaces())
        except Exception:
            self.gaps.add("网卡状态未知")
        try:
            rows=psutil.net_connections("inet")
            bound=listeners(rows,port)
            owners={c.pid for c in bound if c.pid}
            if not owners or any(not c.pid for c in bound):
                self.gaps.add("无法识别服务进程")
                return
            scope=owners.copy()
            for pid in owners:
                scope.update(c.pid for c in psutil.Process(pid).children(recursive=True))
            for c in rows:
                if c.pid not in scope or not c.raddr:
                    continue
                ip=address(c.raddr.ip)
                if ip.is_loopback or ip.is_unspecified:
                    continue
                kind="TCP" if c.type==socket.SOCK_STREAM else "UDP"
                self.links.add(f"PID {c.pid}   {kind}   [{ip}]:{c.raddr.port}   {c.status}")
            self.observed+=1
        except Exception:
            self.gaps.add("套接字或进程信息不完整")

    @property
    def isolated(self):
        return self.samples>=2 and not self.adapters and "网卡状态未知" not in self.gaps

    @property
    def quiet(self):
        return self.observed==self.samples and self.samples>=2 and not self.links and not self.gaps

    def report(self):
        lines=[f"服务及子进程可见   {self.observed}/{self.samples} 次    非回环端点记录 {len(self.links)} 条",
               "活动非回环网卡    "+("、".join(sorted(self.adapters)) or ("未发现" if self.isolated else "未知"))]
        lines.extend(sorted(self.gaps))
        lines.extend(sorted(self.links)[:80])
        lines.append("仅采样系统可见套接字，含入站和局域网。可能漏掉短连接、DNS、无连接 UDP 和独立进程。")
        return "\n".join(lines)


def monitor(port,task,notify):
    evidence=Evidence()
    stop=threading.Event()
    def sample():
        evidence.sample(port)
        notify(f"监测中    已采样 {evidence.samples} 次    非回环端点记录 {len(evidence.links)} 条")
    def loop():
        while not stop.wait(.4):
            sample()
    sample()
    worker=threading.Thread(target=loop,daemon=True)
    worker.start()
    try:
        task()
    finally:
        stop.set()
        worker.join()
        sample()
    return evidence


def candidates(client):
    return [m for m in client.models() if m.kind=="llm" and "cloud" not in m.target.lower()
            and (client.backend==OLLAMA or m.state in ("loaded","single"))]


def verify_local(client,row,listed=False):
    if not listed and row not in candidates(client):
        raise CheckError("本地模型或实例状态已变化，请刷新。")
    if row.backend!=OLLAMA:
        return "本机接口报告实例已加载，未校验权重文件。"
    info=client.call("/api/show",{"model":row.key})
    if info.get("remote_host") or info.get("remote_model"):
        raise CheckError("检测到远程模型，已阻止推理。")
    try:
        _,files=core.assets(core.STORE,row.key,True)
    except (ValueError,KeyError,FileNotFoundError) as exc:
        raise CheckError(f"本地清单或数据层校验失败。核对 OLLAMA_MODELS，从可信备份恢复。{exc}") from exc
    tags=client.call("/api/tags")["models"]
    digest=next((m.get("digest") for m in tags if m["name"]==row.key),None)
    if not digest or digest.removeprefix("sha256:") not in {v for k,v in files.items() if k.is_relative_to(core.STORE/"manifests")}:
        raise CheckError("服务端摘要与本机清单不一致，请核对运行账号与 OLLAMA_MODELS。")
    if row not in candidates(client):
        raise CheckError("校验期间模型状态已改变，请重新刷新。")
    return f"服务端清单一致，已校验 {len(files)} 个文件的 SHA-256。"


def grade(api,ready,generated,evidence):
    checks=[("本地接口",15,api),("模型就绪",20,ready),("推理正文",35,generated),
            ("未发现活动非回环网卡",20,evidence.isolated),("未观察到非回环连接",10,evidence.quiet)]
    score=sum(n for _,n,passed in checks if passed)
    status="本次离线测试通过" if score==100 else ("推理成功，离线条件未确认" if generated else "离线能力未验证")
    return f"{score} / 100    {status}\n"+"\n".join(f"{n if passed else 0:2} / {n}    {label}" for label,n,passed in checks)


def assess(row,notify):
    client=Client(row.backend,row.port)
    api=ready=generated=False
    details=[]
    def task():
        nonlocal api,ready,generated
        try:
            if row not in candidates(client):
                raise CheckError("实例已改变。请在模型中心刷新并加载本地模型。")
            api=True
            details.append(verify_local(client,row,listed=True))
            ready=True
            if row.backend==OLLAMA:
                reply=client.call("/api/generate",dict(model=row.key,prompt="Reply OK",stream=False,options={"num_predict":96}))
                body=reply.get("response")
            else:
                reply=client.call("/v1/chat/completions",dict(model=row.target,stream=False,max_tokens=96,
                                  messages=[{"role":"user","content":"Reply OK"}]))
                body=reply["choices"][0]["message"]["content"]
            if not isinstance(body,str) or not body.strip():
                raise CheckError("未返回正文。检查聊天模板、模型类型和思考长度。")
            generated=True
        except Exception as exc:
            details.append(explain(exc))
    evidence=monitor(row.port,task,notify)
    return "\n\n".join([f"{row.backend}   {row.target}   {row.port}   {time.strftime('%Y-%m-%d %H:%M:%S')}",
                       grade(api,ready,generated,evidence),*details,evidence.report(),
                       "评分只反映本次推理与观察窗口，不能证明永久断网可用。"])
