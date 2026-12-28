"""Shared visual styles and the resource home screen."""
from collections import deque
from pathlib import Path
import time
import json
import tkinter as tk
from tkinter import ttk
import psutil

from dashboard import ink, muted, teal, white, font, stamp
from engines import discover, PORTS

PAPER="#f2f6f8"
BLUE="#3663c3"
AMBER="#b66b0d"


def style_ui(root):
    s=ttk.Style(root)
    s.theme_use("clam")
    s.configure(".",font=(font,10),background=PAPER,foreground=ink)
    s.configure("Treeview",rowheight=32,background=white,fieldbackground=white,
                borderwidth=0,foreground=ink,lightcolor=white,darkcolor=white)
    s.map("Treeview",background=[("selected","#d7f3ec")],foreground=[("selected","#005b50")])
    s.configure("Treeview.Heading",background="#e5edf1",foreground="#426075",padding=6,
                font=(font,9,"bold"),relief="flat")
    s.configure("TButton",background="#e4eef2",foreground=ink,padding=(8,6),borderwidth=0)
    s.map("TButton",background=[("active","#cfe4ea")])
    s.configure("TNotebook",borderwidth=0,tabmargins=0)
    s.configure("TNotebook.Tab",padding=(14,8),background="#e4ecf1",borderwidth=0)
    s.map("TNotebook.Tab",foreground=[("selected",white)],background=[("selected",teal)])
    for name in ("TEntry","TCombobox"):
        s.configure(name,padding=5,fieldbackground=white)
    root.option_add("*Button.cursor","hand2")
    root.option_add("*Button.highlightThickness",0)
    root.option_add("*Button.activeBackground","#135d65")
    root.option_add("*Button.activeForeground",white)


def text(parent,label,color=ink,size=10,bold=False,**kw):
    return tk.Label(parent,text=label,bg=parent.cget("bg"),fg=color,
                    font=(font,size,"bold" if bold else "normal"),**kw)


class Overview:
    def init_home(self):
        self.trends=deque(maxlen=60)
        self.sys_due=0
        self.server_due=0
        self.server_future=None
        self.home_status=None
        self.cpu_ready=False
        self.home_ports=None
        self.history.db.execute("""CREATE TABLE IF NOT EXISTS agent_reports(
            id INTEGER PRIMARY KEY, report TEXT NOT NULL)""")

    def overview(self):
        self.titlebar.config(text="资源总览")
        self.desc.config(text="系统资源每 2 秒采样，服务状态约每 15 秒刷新。点击下方入口查看详情。")
        cards=tk.Frame(self.panel,bg=PAPER)
        cards.pack(fill="x")
        self.values=[]
        for i,(label,color) in enumerate([("CPU 使用率",BLUE),("系统内存",teal),("显存占用",AMBER),("用户盘空间","#7955ae")]):
            cards.columnconfigure(i,weight=1,uniform="sys")
            box=tk.Frame(cards,bg=white,padx=12,pady=9)
            box.grid(row=0,column=i,sticky="ew",padx=(0,9 if i<3 else 0))
            text(box,label,muted,9).pack(anchor="w")
            v=tk.Label(box,text="—",bg=white,fg=color,font=("Segoe UI",19,"bold"))
            v.pack(anchor="w")
            detail=text(box,"等待采样",muted,9)
            detail.pack(anchor="w")
            self.values.append((v,detail))
        main=tk.Frame(self.panel,bg=PAPER)
        main.pack(fill="both",expand=True,pady=12)
        chart=tk.Frame(main,bg=white,padx=12,pady=9)
        chart.pack(side="left",fill="both",expand=True)
        top=tk.Frame(chart,bg=white)
        top.pack(fill="x")
        text(top,"资源趋势",ink,11,True).pack(side="left")
        for label,color in [("显存",AMBER),("内存",teal),("CPU",BLUE)]:
            text(top,"● "+label,color,9).pack(side="right",padx=5)
        self.graph=tk.Canvas(chart,bg=white,highlightthickness=0,width=230,height=95)
        self.graph.pack(fill="both",expand=True)
        self.graph.bind("<Configure>",lambda _:self.plot())
        right=tk.Frame(main,bg=white,width=234,padx=12,pady=9)
        right.pack(side="right",fill="y",padx=(12,0))
        text(right,"本机服务",ink,11,True).pack(anchor="w")
        self.badges={}
        for b in PORTS:
            line=tk.Frame(right,bg=white)
            line.pack(fill="x",pady=5)
            text(line,b,ink,9,True).pack(side="left")
            lab=text(line,"检查中",muted,9,width=13,anchor="e")
            lab.pack(side="right")
            self.badges[b]=lab
        self.scan_time=text(right,"检查服务中…",muted,9)
        self.scan_time.pack(anchor="w",pady=4)
        latest=self.history.db.execute("SELECT report FROM agent_reports ORDER BY id DESC LIMIT 1").fetchone()
        ttk.Separator(right).pack(fill="x",pady=8)
        text(right,"最近一次 Agent 评分",muted,9).pack(anchor="w")
        if latest:
            report=json.loads(latest[0])
            text(right,f"{report['score']} / 100",teal,15,True).pack(anchor="w")
            text(right,report['model'][:23],ink,9).pack(anchor="w")
        else:
            text(right,"尚无测试记录",ink,10).pack(anchor="w")
        self.quick_info=text(self.panel,"",ink,10,False,anchor="w",padx=12,pady=9)
        self.quick_info.config(bg=white)
        self.quick_info.pack(fill="x")
        links=tk.Frame(self.panel,bg=PAPER)
        links.pack(fill="x",pady=(12,0))
        for i,(name,page) in enumerate([("管理模型",8),("查看显存",6),("调度与预算",1),("Agent 测试",4)]):
            links.columnconfigure(i,weight=1,uniform="nav")
            ttk.Button(links,text=name,command=lambda p=page:self.page(p)).grid(
                row=0,column=i,sticky="ew",padx=(0,8 if i<3 else 0))
        self.sys_due=self.server_due=0
        self.update_home()

    def update_home(self):
        if self.current!=9:
            return
        now=time.monotonic()
        if self.server_future and self.server_future.done():
            try:
                self.home_status=self.server_future.result()
                if self.home_ports!={k:v.get().strip() for k,v in self.ports.items()}:
                    self.home_status=None
                    self.server_due=0
                self.home_stamp=stamp(time.time())
            finally:
                self.server_future=None
        if now>=self.server_due and not self.server_future:
            self.server_due=now+15
            ports={k:v.get().strip() for k,v in self.ports.items()}
            self.home_ports=ports
            self.server_future=self.pool.submit(discover,ports)
        if self.home_status:
            models,labels=self.home_status
            for (b,lab),status in zip(self.badges.items(),labels):
                rows=[m for m in models if m.backend==b]
                count=sum(m.state in ("loaded","single") for m in rows)
                ok=status.endswith(" 项")
                lab.config(text=(f"{count} / {len(rows)} 已载入" if ok else
                    "未启动" if "未启动" in status else "连接异常"),fg=teal if ok else muted)
            self.scan_time.config(text="更新于 "+self.home_stamp)
        if now<self.sys_due:
            return
        self.sys_due=now+2
        cpu=psutil.cpu_percent()
        ram=psutil.virtual_memory()
        disk=psutil.disk_usage(str(Path.home()))
        total=sum(t for t,f in self.cards)
        free=sum(f for t,f in self.cards)
        gpu=100*(total-free)/total if self.live and total else None
        used=f"{(ram.total-ram.available)/2**30:.1f} / {ram.total/2**30:.1f} GiB"
        vals=[(f"{cpu:.0f}%" if self.cpu_ready else "—",f"{psutil.cpu_count() or '—'} 个逻辑核心"),
              (f"{ram.percent:.0f}%",used),
              (f"{gpu:.0f}%" if gpu is not None else "—",f"可用 {free:,} MiB" if gpu is not None else
               "采集暂停" if not self.live else "暂无 NVIDIA 读数"),
              (f"{disk.percent:.0f}%",f"可用 {disk.free/2**30:.1f} GiB")]
        for (v,d),(value,detail) in zip(self.values,vals):
            v.config(text=value)
            d.config(text=detail)
        self.trends.append((time.time(),cpu if self.cpu_ready else None,ram.percent,gpu))
        self.cpu_ready=True
        self.quick_info.config(text=f"基础预留  {self.policy.base:,} MiB       应用预算  {len(self.policy.budgets)} 项       "
            f"保护  {len(self.policy.protected)} 项       自动释放  {len(self.armed)} 项")
        self.plot()

    def plot(self):
        if self.current!=9:
            return
        c=self.graph
        c.delete("all")
        w,h=c.winfo_width()-10,c.winfo_height()-25
        if w<100 or h<45:
            return
        for v in (0,50,100):
            y=h-(h-13)*v/100
            c.create_line(45,y,w,y,fill="#e2ebef")
            c.create_text(38,y,anchor="e",text=f"{v}%",fill=muted)
        end=time.time()
        span=min(120,max(15,int(end-self.trends[0][0])+1)) if self.trends else 15
        for j,color in enumerate([BLUE,teal,AMBER],1):
            prior=None
            for pt in self.trends:
                t,v=pt[0],pt[j]
                if v is None or t<end-span:
                    prior=None
                    continue
                x=w-(w-45)*(end-t)/span
                y=h-(h-13)*v/100
                if prior and t-prior[0]<5:
                    c.create_line(*prior[1:],x,y,fill=color,width=2)
                prior=(t,x,y)
            if prior:
                c.create_oval(x-3,y-3,x+3,y+3,fill=color,outline=white)
        c.create_text(45,h+14,text=f"{span} 秒前",anchor="w",fill=muted)
        c.create_text(w,h+14,text="现在",anchor="e",fill=muted)
