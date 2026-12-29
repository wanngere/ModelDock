"""The unified runtime panel. Only explicit user actions contact local servers."""
import tkinter as tk
from tkinter import messagebox, ttk
from dashboard import font, ink, teal, muted, white, stamp
from studio import icon, PAPER
from engines import Client, PORTS, discover

STATES = {"loaded":"已加载","unloaded":"未加载","single":"单模型","loading":"加载中",
          "unloading":"卸载中","sleeping":"休眠中"}


def table(parent, columns):
    frame = tk.Frame(parent)
    frame.pack(fill="both",expand=True)
    tree = ttk.Treeview(frame,columns=list(columns),show="headings",height=3,selectmode="browse")
    for title,width in columns.items():
        tree.heading(title,text=title,anchor="w")
        tree.column(title,width=width,minwidth=70,anchor="w")
    scroll = ttk.Scrollbar(frame,command=tree.yview)
    scroll.pack(side="right",fill="y")
    horizontal = ttk.Scrollbar(frame,orient="horizontal",command=tree.xview)
    def set_horizontal(start, end):
        horizontal.set(start, end)
        if float(start) <= 0 and float(end) >= 1:
            horizontal.pack_forget()
        elif not horizontal.winfo_manager():
            horizontal.pack(side="bottom",fill="x",before=tree)
    tree.config(yscrollcommand=scroll.set,xscrollcommand=set_horizontal)
    tree.pack(fill="both",expand=True)
    return tree


class Hub:
    @staticmethod
    def empty_hint(tree, key, label):
        return tk.Label(tree, bg=white, fg=muted, font=(font,10), text=label,
                        image=icon(tree,key,"#7e97b6",26),compound="left",padx=6)

    def runtime_page(self):
        self.titlebar.config(text="模型中心")
        self.desc.config(text="在本机启动所需服务，刷新后选择模型。llama.cpp 动态加载需要路由模式。")
        db = self.history.db
        db.execute("""CREATE TABLE IF NOT EXISTS comparisons(
            t INTEGER, backend TEXT, port INTEGER, model TEXT, instance TEXT, tokens INTEGER, elapsed REAL)""")
        head = tk.Frame(self.panel,bg=white,padx=8,pady=9)
        head.pack(fill="x")
        for name,var in self.ports.items():
            tk.Label(head,text=name,bg=white,fg=ink).pack(side="left",padx=(6,4))
            ttk.Entry(head,width=6,textvariable=var).pack(side="left",padx=(0,8))
        tk.Button(head,text="刷新全部",command=self.scan,bg=teal,fg=white,bd=0,
                  padx=12,pady=6).pack(side="right")
        self.connections = tk.Label(self.panel,fg=muted,bg=PAPER,wraplength=760,justify="left")
        self.connections.pack(anchor="w",pady=6)
        search = tk.Frame(self.panel,bg=white,padx=12,pady=9)
        search.pack(fill="x")
        self.model_count = tk.Label(search,bg=white,fg=ink,font=(font,11,"bold"))
        self.model_count.pack(side="left")
        self.model_query = tk.StringVar()
        self.loaded_only = tk.BooleanVar()
        ttk.Button(search,text="重置",command=self.reset_filters).pack(side="right")
        self.model_input = ttk.Entry(search,textvariable=self.model_query,width=20)
        self.model_input.pack(side="right",padx=6)
        tk.Label(search,text="  搜索",image=icon(search,"search",muted,16),compound="left",
                 bg=white,fg=muted).pack(side="right")
        tk.Checkbutton(search,text="仅看已加载",variable=self.loaded_only,command=self.filter_models,
                       bg=white).pack(side="right",padx=12)
        self.model_query.trace_add("write",lambda *_:self.filter_models())
        self.model_input.bind("<Escape>",lambda _:self.reset_filters())
        self.listing = table(self.panel,{"后端":108,"模型":224,"实例":164,"类型":82,"状态":88})
        self.listing.tag_configure("loaded",foreground=teal)
        self.no_models = self.empty_hint(self.listing,8,"")
        controls = tk.Frame(self.panel,bg=white,pady=7,padx=6)
        controls.pack(fill="x")
        for name,task in [("加载","load"),("卸载","unload"),("测速","bench")]:
            style = {"load":"Accent.TButton","unload":"Danger.TButton"}.get(task,"TButton")
            ttk.Button(controls,text=name,style=style,command=lambda a=task:self.manage(a)).pack(side="left",padx=4)
        self.feedback = tk.StringVar(value="卸载只释放实例，不删除模型文件。")
        tk.Label(controls,textvariable=self.feedback,bg=white,fg=ink,justify="left",
                 wraplength=400).pack(side="left",padx=6)
        tk.Label(self.panel,text="最近 100 次测速    /    端到端吞吐量，含提示处理与等待时间",
                 fg=muted,bg="#f2f6f8").pack(anchor="w",pady=6)
        self.results = table(self.panel,{"时间":145,"后端":130,"模型或实例":170,
                                         "Token":74,"耗时 s":80,"tok/s":86})
        self.no_records = self.empty_hint(self.results,7,"   暂无测速记录，选中对话模型后点击「测速」")
        self.populate(self.inventory)
        self.records()

    def records(self):
        self.results.delete(*self.results.get_children())
        for t,b,p,k,instance,n,d in self.history.db.execute(
                "SELECT * FROM comparisons ORDER BY rowid DESC LIMIT 100"):
            self.results.insert("","end",values=(stamp(t),f"{b} · {p}",instance or k,n,
                                                f"{d:.3f}",f"{n/d:.2f}"))

        if self.results.get_children():
            self.no_records.place_forget()
        else:
            self.no_records.place(relx=.5,rely=.5,y=16,anchor="center")

    def reset_filters(self):
        self.loaded_only.set(False)
        self.model_query.set("")

    def filter_models(self):
        selected = self.listing.selection()
        focus = self.inventory[0][int(selected[0])] if selected else None
        self.populate(self.inventory,focus)

    def populate(self, result, focus=None):
        self.inventory = result
        rows, status = result
        self.connections.config(text="     |     ".join(status))
        self.listing.delete(*self.listing.get_children())
        query = self.model_query.get().strip().casefold()
        for i,m in enumerate(rows):
            if self.loaded_only.get() and m.state not in ("loaded","single"):
                continue
            if query not in " ".join((m.backend,m.key,m.instance or "",m.kind)).casefold():
                continue
            # Keep the inventory index even when earlier rows are filtered out.
            self.listing.insert("","end",iid=str(i),tags=(m.state,),values=(
                m.backend,m.key,m.instance or "—",m.kind,STATES.get(m.state,m.state)))
            if focus and (m.backend,m.key)==(focus.backend,focus.key):
                self.listing.selection_set(str(i))
                self.listing.see(str(i))

        count = len(self.listing.get_children())
        self.model_count.config(text=f"模型列表    {count} / {len(rows)}")
        if count:
            self.no_models.place_forget()
        else:
            hint = ("没有符合条件的模型，请调整筛选或重置" if rows else
                    "点击「刷新全部」获取本机模型" if status == ["等待刷新"] else
                    "未发现模型，请检查本机服务和端口后刷新")
            self.no_models.config(text="   "+hint)
            self.no_models.place(relx=.5,rely=.5,y=16,anchor="center")

    def scan(self):
        ports = {name:var.get().strip() for name,var in self.ports.items()}
        def done(result):
            self.populate(result)
            self.feedback.set(f"已刷新，共 {len(result[0])} 项。" + ("请选择模型。" if result[0] else ""))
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
