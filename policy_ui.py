"""Scheduler controls. Only Tk owns mutable policy state and SQLite."""
from dataclasses import asdict
import json
import time
import tkinter as tk
from tkinter import messagebox, ttk
from threading import Event
from dashboard import action, teal, ink, muted, white, stamp
from hub import table
from scheduler import Policy, IdleClock, choose, snapshot, execute


class Policies:
    def start_policy(self):
        db=self.history.db
        db.executescript("""
        CREATE TABLE IF NOT EXISTS policy(id INTEGER PRIMARY KEY, data TEXT);
        CREATE TABLE IF NOT EXISTS events(t INTEGER, detail TEXT);
        """)
        data=db.execute("SELECT data FROM policy WHERE id=1").fetchone()
        self.policy=Policy(**json.loads(data[0])) if data else Policy()
        self.armed=set()
        self.cancel_policy=Event()
        self.clock=IdleClock()
        self.idle={}
        self.snap=None
        self.checking=None
        self.next_check=0
        self.scheduler_info=tk.StringVar(value="点击刷新检查本机显存和驻留实例。")
        self.last_action=tk.StringVar(value="自动释放默认关闭。仅对本次勾选的实例生效。")
        self.base=tk.StringVar(value=str(self.policy.base))
        self.delay=tk.StringVar(value=str(self.policy.minutes))
        self.pressure=tk.BooleanVar(value=self.policy.pressure_only)
        for var in self.ports.values():
            var.trace_add("write", self.port_changed)

    def port_changed(self,*_):
        self.disarm()
        self.snap=None

    def disarm(self):
        self.cancel_policy.set()
        self.armed.clear()
        self.clock=IdleClock()
        self.idle={}
        self.last_action.set("已停止自动释放。已提交的卸载请求无法撤回。")
        self.draw_policy()

    def record(self, text):
        self.last_action.set(text)
        with self.history.db as db:
            db.execute("INSERT INTO events VALUES(?,?)",(int(time.time()),text))
            db.execute("DELETE FROM events WHERE rowid NOT IN (SELECT rowid FROM events ORDER BY rowid DESC LIMIT 200)")
        self.draw_policy()

    def persist(self, text):
        with self.history.db as db:
            db.execute("INSERT OR REPLACE INTO policy VALUES(1,?)",(json.dumps(asdict(self.policy)),))
        self.disarm()
        self.next_check=0
        self.record(text+" · 已保存，自动释放需重新开启")

    def policy_tick(self):
        # Called from Tk's monitor timer. The same worker serializes all model mutations.
        if self.checking:
            task,mode,settings,ports=self.checking
            if not task.done():
                return
            self.checking=None
            self.next_check=time.monotonic()+6
            try:
                value=task.result()
                if mode=="release":
                    self.busy=False
                    self.record(value)
                    self.next_check=0
                    return
                if settings!=asdict(self.policy) or ports!=self.server_ports():
                    self.next_check=0
                    return
                self.snap=value
                self.idle=self.clock.update(value,time.monotonic())
                before=set(self.armed)
                self.armed.intersection_update(e.identity for e in value.rows)
                if before!=self.armed:
                    self.record("已移除离线或不再驻留的自动释放项。")
                self.draw_policy()
                if self.busy or not self.live:
                    return
                if mode=="plan" and self.current==1:
                    self.confirm_plan()
                elif self.armed:
                    plan=choose(value,self.policy,self.idle,self.armed)
                    if plan:
                        self.dispatch(plan,True)
            except Exception as exc:
                self.busy=False if mode=="release" else self.busy
                self.snap=None
                self.disarm()
                self.scheduler_info.set("调度暂停 · "+str(exc)[:105])
                self.draw_policy()
            return
        if (self.armed or self.current==1) and self.live and not self.busy and time.monotonic()>=self.next_check:
            self.inspect_policy()

    def server_ports(self):
        values={b:int(v.get().strip()) for b,v in self.ports.items()}
        if any(not 1<=p<=65535 for p in values.values()) or len(set(values.values()))!=len(values):
            raise ValueError("请在模型中心填写互不相同的有效端口")
        return values

    def inspect_policy(self,mode="scan"):
        if self.busy or self.checking:
            self.last_action.set("正在检查。请等待本次刷新结束。")
            return
        if not self.live:
            self.scheduler_info.set("采集已暂停，请先在实时显存页恢复。")
            return
        try:
            ports=self.server_ports()
        except ValueError as e:
            self.scheduler_info.set(str(e))
            return
        settings=asdict(self.policy)
        self.checking=(self.pool.submit(snapshot,ports,Policy(**settings)),mode,settings,ports)
        if mode=="plan" or self.snap is None:
            self.scheduler_info.set("正在核对显存、应用与后端状态…")

    def dispatch(self,plan,automatic):
        self.busy=True
        self.last_action.set("正在卸载并复测，请稍候…")
        self.cancel_policy=Event()
        self.armed.difference_update(e.identity for e in plan)
        self.clock=IdleClock()
        task=self.pool.submit(execute,plan,self.snap,Policy(**asdict(self.policy)),automatic,self.cancel_policy.is_set)
        self.checking=(task,"release",None,None)

    def confirm_plan(self):
        s=self.snap
        plan=choose(s,self.policy,self.idle)
        if not plan:
            self.last_action.set("已满足预留目标。" if s.free>=s.goal else "没有可释放项，请检查保护状态、连接或后端。")
            return
        lines=[f"{e.model.backend}  /  {e.model.target}    "+("未知" if e.size is None else f"约 {e.size} MiB") for e in plan]
        self.busy=True
        try:
            yes=messagebox.askyesno("确认调度",f"空闲 {s.free} → 目标 {s.goal} MiB\n"+"\n".join(lines)+
                "\n\n计划可能只满足部分缺口。卸载可中断请求，请确认没有任务。",default="no")
        finally:
            self.busy=False
        if yes:
            self.dispatch(plan,False)

    def selected_policy(self):
        ids=self.residents.selection()
        if self.snap and ids:
            return self.snap.rows[int(ids[0])]
        self.last_action.set("请先选中一个驻留模型。")

    def change_model(self,protect):
        if self.busy:
            return
        entry=self.selected_policy()
        if not entry:
            return
        key=entry.identity
        if protect:
            keys=self.policy.protected
            keys.remove(key) if key in keys else keys.append(key)
            self.persist("已更新保护名单")
        elif key in self.armed:
            self.armed.remove(key)
            self.record("已关闭自动释放 · "+key)
        elif key in self.policy.protected or entry.size==0 or not self.live:
            self.last_action.set("请先恢复采集，确认有显存占用并取消保护。")
        else:
            p=self.policy
            when="且空闲显存低于目标" if p.pressure_only else "，无论显存余量"
            self.busy=True
            try:
                yes=messagebox.askyesno("启用本次自动释放",f"{key}\n连续 {p.minutes} 分钟未观察到后端连接{when}时自动卸载。"
                    "\n采样可能漏掉短请求或应用内部推理。仅对允许中断的实例开启。",default="no")
            finally:
                self.busy=False
            if yes:
                self.armed.add(key)
                self.clock=IdleClock()
                self.idle={}
                self.next_check=0
                self.record("已开启自动释放 · "+key)

    def save_limits(self):
        if self.busy:
            return
        try:
            base,delay=int(self.base.get()),int(self.delay.get())
            if not 0<=base<=1048576 or not 1<=delay<=1440:
                raise ValueError
        except ValueError:
            self.last_action.set("基础预留应为 0–1048576 MiB，闲置应为 1–1440 分钟。")
            return
        self.policy.base,self.policy.minutes,self.policy.pressure_only=base,delay,self.pressure.get()
        self.persist("已修改调度阈值")

    def budget_rule(self,remove=False):
        if self.busy:
            return
        name=self.exe.get().strip().casefold()
        if remove:
            ids=self.apps.selection()
            if not ids:
                self.last_action.set("请先选择要移除的应用规则。")
                return
            self.policy.budgets.pop(self.apps.item(ids[0],"values")[0],None)
        else:
            try:
                n=int(self.amount.get())
                if not 1<=n<=1048576 or not name.endswith(".exe") or any(c in name for c in '/\\:*?"<>|'):
                    raise ValueError
            except ValueError:
                self.last_action.set("请填进程文件名（例如 blender.exe）和正整数 MiB。")
                return
            self.policy.budgets[name]=n
        self.persist("已更新应用预算")

    def draw_policy(self):
        if self.current!=1 or not hasattr(self,"residents") or not self.residents.winfo_exists():
            return
        s=self.snap
        if s:
            self.scheduler_info.set(f"空闲 {s.free:,} / {s.total:,} MiB     预留 {s.goal:,}     缺口 {max(0,s.goal-s.free):,}     自动 {len(self.armed)} 项")
            self.policy_status.config(text="    |    ".join(s.status))
        else:
            self.policy_status.config(text="等待有效读数")
        def refill(tree,rows):
            selection=tree.selection()
            old=tree.item(selection[0],"values")[:2] if selection else None
            tree.delete(*tree.get_children())
            for i,values in enumerate(rows):
                tree.insert("","end",iid=str(i),values=values)
                if old and tree.item(str(i),"values")[:2]==old:
                    tree.selection_set(str(i))
        data=[]
        for e in s.rows if s else []:
            m=e.model
            state="已保护" if e.identity in self.policy.protected else "自动" if e.identity in self.armed else "手动"
            age="有连接或未知" if m.port in s.busy else f"{int(self.idle.get(e.identity,0))} 秒"
            data.append((m.backend,m.target,e.size if e.size is not None else "未知",age,state))
        refill(self.residents,data)
        data=[]
        for name,limit in self.policy.budgets.items():
            running=s and name in s.apps
            used=s.apps.get(name) if running else None
            state="待检测" if not s else "未运行" if not running else "超预算" if used is not None and used>limit else "运行中"
            data.append((name,limit,used if used is not None else "—",max(0,limit-(used or 0)) if running else 0,state))
        refill(self.apps,data)
        refill(self.journal,[(stamp(t),note) for t,note in self.history.db.execute(
            "SELECT * FROM events ORDER BY rowid DESC LIMIT 200")])

    def policy_page(self):
        self.titlebar.config(text="显存调度")
        self.desc.config(text="单张 NVIDIA 显卡   /   按后端连接估算闲置，约每 6 秒检查。自动释放仅本次会话有效。")
        tk.Label(self.panel,textvariable=self.scheduler_info,bg=white,fg=teal,font=("Microsoft YaHei UI",11,"bold"),
                 anchor="w",padx=12,pady=9,wraplength=650).pack(fill="x")
        line=tk.Frame(self.panel,bg=white,pady=6)
        line.pack(fill="x")
        for label,v in [("基础预留 MiB",self.base),("闲置分钟",self.delay)]:
            tk.Label(line,text=label,bg=white,fg=ink).pack(side="left",padx=6)
            ttk.Entry(line,textvariable=v,width=7).pack(side="left")
        tk.Checkbutton(line,text="仅在有缺口时自动释放",variable=self.pressure,bg=white).pack(side="left",padx=6)
        action(line,"保存规则",self.save_limits)
        book=ttk.Notebook(self.panel)
        tk.Label(self.panel,textvariable=self.last_action,fg=ink,bg=white,anchor="w",padx=10,pady=8,
                 wraplength=650,justify="left").pack(side="bottom",fill="x")
        book.pack(fill="both",expand=True,pady=10)
        models,budgets,log=[tk.Frame(book,bg=white) for _ in range(3)]
        for pane,label in [(models," 驻留实例 "),(budgets," 应用预算 "),(log," 执行记录 ")]:
            book.add(pane,text=label)
        self.policy_status=tk.Label(models,bg=white,fg=muted,wraplength=650)
        self.policy_status.pack(anchor="w",padx=8,pady=6)
        buttons=tk.Frame(models,bg=white,pady=7)
        buttons.pack(side="bottom",fill="x")
        for label,fn in [("刷新",self.inspect_policy),("预览计划",lambda:self.inspect_policy("plan")),
            ("切换保护",lambda:self.change_model(True)),("切换自动",lambda:self.change_model(False)),("停止自动",self.disarm)]:
            action(buttons,label,fn)
        self.residents=table(models,{"后端":110,"模型或实例":210,"估计 MiB":95,"观察闲置":130,"策略":75})
        tk.Label(budgets,text="进程运行时叠加预留。占用未知按全额预留，超过预算只提示，不限制进程。",
                 bg=white,fg=muted,wraplength=650).pack(anchor="w",padx=8,pady=7)
        bar=tk.Frame(budgets,bg=white,pady=7)
        bar.pack(side="bottom",fill="x")
        self.exe=tk.StringVar(value="blender.exe")
        self.amount=tk.StringVar(value="2048")
        for var,width in [(self.exe,20),(self.amount,8)]:
            ttk.Entry(bar,textvariable=var,width=width).pack(side="left",padx=6)
        action(bar,"保存 MiB 预算",self.budget_rule)
        action(bar,"移除选中",lambda:self.budget_rule(True))
        self.apps=table(budgets,{"进程名":165,"预算 MiB":100,"计算占用":95,"追加预留":100,"状态":90})
        self.journal=table(log,{"时间":150,"操作记录":720})
        self.next_check=0
        self.draw_policy()
