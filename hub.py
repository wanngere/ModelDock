"""The unified runtime panel. Only explicit user actions contact local servers."""
import tkinter as tk
from tkinter import messagebox, ttk
from dashboard import action, ink, teal, muted, white, stamp
from engines import Client, PORTS, discover

STATES = {"loaded":"已加载","unloaded":"未加载","single":"单模型","loading":"加载中",
          "unloading":"卸载中","sleeping":"休眠中"}


def table(parent, columns):
    frame = tk.Frame(parent)
    frame.pack(fill="both",expand=True)
    tree = ttk.Treeview(frame,columns=list(columns),show="headings",height=3,selectmode="browse")
    for title,width in columns.items():
        tree.heading(title,text=title)
        tree.column(title,width=width,minwidth=70,anchor="w")
    scroll = ttk.Scrollbar(frame,command=tree.yview)
    scroll.pack(side="right",fill="y")
    horizontal = ttk.Scrollbar(frame,orient="horizontal",command=tree.xview)
    horizontal.pack(side="bottom",fill="x")
    tree.config(yscrollcommand=scroll.set,xscrollcommand=horizontal.set)
    tree.pack(fill="both",expand=True)
    return tree


class Hub:
    def runtime_page(self):
        self.titlebar.config(text="模型中心")
        self.desc.config(text="在本机启动所需服务，刷新后选择模型。llama.cpp 动态加载需要路由模式。")
        db = self.history.db
        db.execute("""CREATE TABLE IF NOT EXISTS comparisons(
            t INTEGER, backend TEXT, port INTEGER, model TEXT, instance TEXT, tokens INTEGER, elapsed REAL)""")
        if not hasattr(self,"ports"):
            self.ports = {b:tk.StringVar(value=str(p)) for b,p in PORTS.items()}
            self.inventory = ([],["等待刷新"])
        head = tk.Frame(self.panel,bg=white,padx=8,pady=9)
        head.pack(fill="x")
        for name,var in self.ports.items():
            tk.Label(head,text=name,bg=white,fg=ink).pack(side="left",padx=(6,4))
            ttk.Entry(head,width=6,textvariable=var).pack(side="left",padx=(0,8))
        tk.Button(head,text="刷新全部",command=self.scan,bg=teal,fg=white,bd=0,
                  padx=12,pady=6).pack(side="right")
        self.connections = tk.Label(self.panel,fg=muted,bg="#f2f6f8",wraplength=670,justify="left")
        self.connections.pack(anchor="w",pady=6)
        self.listing = table(self.panel,{"后端":108,"模型":224,"实例":164,"类型":82,"状态":88})
        self.listing.tag_configure("loaded",foreground=teal)
        controls = tk.Frame(self.panel,bg=white,pady=7,padx=6)
        controls.pack(fill="x")
        for name,task in [("加载","load"),("卸载","unload"),("测速","bench")]:
            action(controls,name,lambda a=task:self.manage(a))
        self.feedback = tk.StringVar(value="卸载只释放实例，不删除模型文件。")
        tk.Label(controls,textvariable=self.feedback,bg=white,fg=ink,justify="left",
                 wraplength=400).pack(side="left",padx=6)
        tk.Label(self.panel,text="最近 100 次测速    /    端到端吞吐量，含提示处理与等待时间",
                 fg=muted,bg="#f2f6f8").pack(anchor="w",pady=6)
        self.results = table(self.panel,{"时间":145,"后端":130,"模型或实例":170,
                                         "Token":74,"耗时 s":80,"tok/s":86})
        self.populate(self.inventory)
        self.records()

    def records(self):
        self.results.delete(*self.results.get_children())
        for t,b,p,k,instance,n,d in self.history.db.execute(
                "SELECT * FROM comparisons ORDER BY rowid DESC LIMIT 100"):
            self.results.insert("","end",values=(stamp(t),f"{b} · {p}",instance or k,n,
                                                f"{d:.3f}",f"{n/d:.2f}"))

    def populate(self, result, focus=None):
        self.inventory = result
        rows, status = result
        self.connections.config(text="     |     ".join(status))
        self.listing.delete(*self.listing.get_children())
        for i,m in enumerate(rows):
            self.listing.insert("","end",iid=str(i),tags=(m.state,),values=(
                m.backend,m.key,m.instance or "—",m.kind,STATES.get(m.state,m.state)))
            if focus and (m.backend,m.key)==(focus.backend,focus.key):
                self.listing.selection_set(str(i))
                self.listing.see(str(i))

    def scan(self):
        ports = {name:var.get().strip() for name,var in self.ports.items()}
        def done(result):
            self.populate(result)
            self.feedback.set(f"已刷新，共 {len(result[0])} 项。请选择模型。")
        self.run(lambda:discover(ports),done)

    def manage(self, task):
        if self.busy:
            return
        selected = self.listing.selection()
        if not selected:
            self.feedback.set("请先刷新并选择模型。")
            return
        row = self.inventory[0][int(selected[0])]
        ports = {name:var.get().strip() for name,var in self.ports.items()}
        if ports[row.backend]!=str(row.port):
            self.feedback.set("端口已修改，请先刷新。")
            return
        if task=="unload" and not messagebox.askyesno(
                "确认卸载",f"{row.backend}   {row.target}\n可能中断运行中的任务。确定卸载？",default="no"):
            return
        def work():
            value = Client(row.backend,row.port).perform(row,task)
            return value,discover(ports)
        def done(result):
            value,inventory = result
            self.populate(inventory,row)
            if task=="bench":
                with self.history.db:
                    self.history.db.execute("INSERT INTO comparisons VALUES(?,?,?,?,?,?,?)",value)
                self.records()
                self.feedback.set(f"{row.backend}    {value[-2]/value[-1]:.2f} tok/s    ·    {value[-1]:.3f} s")
            else:
                self.feedback.set(value)
        self.run(work,done)
