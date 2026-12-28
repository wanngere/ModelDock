"""Single NVIDIA GPU placement policy. All network and process I/O runs off Tk."""
from dataclasses import dataclass, field, replace
import subprocess
import time
import psutil
from engines import Client, OLLAMA, LLAMA, STUDIO, discover

MIB = 1024 ** 2


@dataclass
class Policy:
    base: int = 1024
    minutes: int = 10
    pressure_only: bool = True
    budgets: dict = field(default_factory=dict)
    protected: list = field(default_factory=list)


@dataclass(frozen=True)
class Entry:
    model: object
    size: int | None
    mark: str = ""

    @property
    def identity(self):
        m = self.model
        return f"{m.backend}:{m.port} / {m.key} / {m.target}"


@dataclass
class Snapshot:
    total: int
    free: int
    goal: int
    apps: dict
    rows: list
    busy: set
    status: list
    listeners: dict


def smi(query):
    return subprocess.check_output(["nvidia-smi", "--query-"+query, "--format=csv,noheader,nounits"],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), text=True, timeout=8).strip()


def memory():
    rows = smi("gpu=memory.total,memory.free").splitlines()
    if len(rows) != 1:
        raise ValueError("调度仅支持单张 NVIDIA 显卡，多卡仍可在实时显存页查看。")
    total, free = map(int,rows[0].split(","))
    if not 0 <= free <= total or not total:
        raise ValueError("显存读数无效，已跳过调度。")
    return total,free


def processes(budgets):
    if not budgets:
        return {}
    pids = {}
    for p in psutil.process_iter(["name"]):
        name = (p.info["name"] or "").casefold()
        if name in budgets:
            pids.setdefault(name,set()).add(p.pid)
    amounts = {}
    if pids:
        try:
            for line in smi("compute-apps=pid,used_gpu_memory").splitlines():
                pid, used = line.split(",",1)
                if used.strip().isdigit():
                    amounts[int(pid)] = int(used)
        except (OSError,subprocess.SubprocessError,ValueError):
            amounts = {}
    # WDDM often omits per-process usage. Do not display missing values as zero.
    return {name:sum(amounts[i] for i in ids) if ids<=amounts.keys() else None
            for name,ids in pids.items()}


def target(policy, apps, total):
    extra = sum(max(0,policy.budgets[name]-(used or 0)) for name,used in apps.items())
    return min(total,policy.base+extra)


def connections(ports):
    listening, busy = {}, set()
    for c in psutil.net_connections(kind="tcp"):
        if c.laddr and c.laddr.port in ports:
            if c.status == psutil.CONN_LISTEN and c.pid:
                listening[c.laddr.port] = c.pid
            elif c.status in (psutil.CONN_ESTABLISHED,psutil.CONN_SYN_RECV,psutil.CONN_CLOSE_WAIT):
                busy.add(c.laddr.port)
    return listening,busy | (set(ports)-listening.keys())


def snapshot(ports, policy):
    total,free = memory()
    apps = processes(policy.budgets)
    models,status = discover(ports)
    entries = [Entry(m,m.vram,m.activity) for m in models if m.state=="loaded"]
    listening,busy = connections({entry.model.port for entry in entries})
    return Snapshot(total,free,target(policy,apps,total),apps,entries,busy,status,listening)


def eligible(entry, snap, policy):
    return entry.identity not in policy.protected and entry.model.port not in snap.busy and entry.size!=0


class IdleClock:
    """Forget continuity on connection, changed lease, PID, long gap or missing row."""
    def __init__(self):
        self.since = {}
        self.last = None

    def update(self,snap,now):
        if self.last is None or now-self.last>25:
            self.since.clear()
        self.last=now
        current={}
        for e in snap.rows:
            if e.model.port in snap.busy:
                continue
            key=(e.identity,e.mark,snap.listeners.get(e.model.port))
            current[key]=self.since.get(key,now)
        self.since=current
        return {k[0]:now-t for k,t in current.items()}


def choose(snap, policy, idle, armed=None):
    """Manual: best fit. Auto: require individual consent, continuity and timeout."""
    automatic = armed is not None
    gap = snap.goal-snap.free
    any_idle = automatic and not policy.pressure_only
    if gap<=0 and not any_idle:
        return []
    pool = [e for e in snap.rows if eligible(e,snap,policy) and
            (not automatic or (e.identity in armed and idle.get(e.identity,0)>=policy.minutes*60))]
    result=[]
    while pool and (gap>0 or any_idle):
        def score(e):
            age=-idle.get(e.identity,0)
            if any_idle:
                return (0,age,0)
            if e.size is None:
                return (2,0,age)
            return (0,e.size,age) if e.size>=gap else (1,-e.size,age)
        item=min(pool,key=score)
        result.append(item)
        pool.remove(item)
        if automatic or item.size is None:
            break
        gap-=item.size
    return result


def execute(plan, initial, policy, automatic=False, cancelled=lambda:False):
    notes=[]
    for entry in plan:
        m=entry.model
        try:
            total,free=memory()
            goal=target(policy,processes(policy.budgets),total)
            if free>=goal and (not automatic or policy.pressure_only):
                break
            client=Client(m.backend,m.port)
            def guard():
                listeners,busy=connections({m.port})
                if (cancelled() or m.port in busy or entry.identity in policy.protected or
                    listeners.get(m.port)!=initial.listeners.get(m.port)):
                    raise ValueError("有连接、状态变化或已取消，请重新检查")
            guard()
            client.perform(m,"unload",guard=guard)
            notes.append(f"已卸载 {m.backend} / {m.target}")
            time.sleep(1)
        except Exception as exc:
            notes.append(f"已停止 {m.target} · {exc}")
            break
    try:
        notes.append(f"实测空闲 {memory()[1]} MiB")
    except Exception:
        notes.append("复测失败，请刷新")
    return "  ·  ".join(notes)
