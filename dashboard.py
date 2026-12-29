import time
import os
import queue
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import ttk, messagebox
import metrics
import core

ink="#162d45"
teal="#007567"
muted="#587087"
white="#ffffff"
font="Microsoft YaHei UI" if os.name=="nt" else "Noto Sans CJK SC"


def stamp(t):
    return time.strftime("%m-%d  %H:%M:%S",time.localtime(t))


def action(parent,title,fn):
    tk.Button(parent,text=title,command=fn,bg=teal,fg=white,activebackground="#00594f",
              activeforeground=white,bd=0,padx=14,pady=7,cursor="hand2").pack(side="left",padx=4)


class Dashboard:
    def start_monitor(self):
        self.history=metrics.History()
        self.sensor=ThreadPoolExecutor(1)
        self.events=queue.Queue()
        self.cards=[]
        self.error="正在读取 NVIDIA 显存…"
        self.tray=None
        self.index=0
        self.period=60
        self.latest=0
        self.live=True
        self.paused=False
        self.future=None
        self.tick()

    def tick(self):
        while not self.events.empty():
            cmd=self.events.get()
            if cmd=="ready":
                self.withdraw()
            else:
                self.deiconify()
                self.lift()
                if cmd=="quit":
                    if not self.busy:
                        self.close()
                        return
                    self.close()
        if self.future is not None and self.future.done():
            try:
                self.cards=self.future.result()
                if not self.cards:
                    raise RuntimeError("无显卡")
                self.latest=int(time.time())
                self.history.add(self.cards,self.latest)
                self.error=""
            except Exception as e:
                self.cards=[]
                self.error="采集失败，请检查 NVIDIA 驱动与 nvidia-smi。\n"+str(e)
            self.future=None
            self.refresh()
        if self.live and not self.future and time.monotonic()>=getattr(self,"due",0):
            self.future=self.sensor.submit(core.gpu)
            self.due=time.monotonic()+(10 if self.error and self.latest==0 and hasattr(self,'due') else 2)
        self.tick_job=self.after(250,self.tick)
        if self.current==9:
            self.update_home()
        if self.current==4 and self.busy:
            while not self.lab_progress.empty():
                self.lab_note.set("正在测试 · "+self.lab_progress.get())
        if hasattr(self,"checking"):
            self.policy_tick()

    def background(self):
        if os.name!="nt":
            self.iconify()
            return
        if self.tray:
            self.withdraw()
            return
        try:
            import pystray
            from portable import VERSION
            from PIL import Image,ImageDraw
            icon=Image.new("RGBA",(64,64),teal)
            draw=ImageDraw.Draw(icon)
            for x,h in [(10,20),(26,43),(42,31)]:
                draw.rectangle((x,54-h,x+10,54),fill=white)
            def open_app(icon,item):
                self.events.put("show")
            def quit_app(icon,item):
                self.events.put("quit")
            def ready(icon):
                icon.visible=True
                self.events.put("ready")
            self.tray=pystray.Icon("ModelDock",icon,f"ModelDock {VERSION}",pystray.Menu(
                pystray.MenuItem("打开工作台",open_app,default=True),pystray.MenuItem("退出",quit_app)))
            self.tray.run_detached(ready)
        except Exception:
            self.tray=None
            self.iconify()

    def monitor_page(self):
        self.titlebar.config(text="实时显存")
        self.desc.config(text="NVIDIA  /  每 2 秒采样一次，后台继续记录。右上角关闭按钮退出程序。")
        head=tk.Frame(self.panel,bg=white)
        head.pack(fill="x",pady=(0,12))
        self.pick=ttk.Combobox(head,width=9,state="readonly")
        self.pick.pack(side="left",padx=12,pady=12)
        def select(_):
            self.index=self.pick.current()
            self.refresh()
        self.pick.bind("<<ComboboxSelected>>",select)
        for seconds,label in [(60,"1 分钟"),(300,"5 分钟"),(3600,"1 小时")]:
            ttk.Button(head,text=label,command=lambda n=seconds:self.window(n)).pack(side="left",padx=2)
        self.pausebutton=ttk.Button(head,command=self.toggle)
        self.pausebutton.pack(side="right",padx=12)
        row=tk.Frame(self.panel,bg="#f2f6f8")
        row.pack(fill="x")
        self.kpis=[]
        for i,title in enumerate(["当前占用","已用  /  MiB","空闲  /  MiB","总量  /  MiB"]):
            row.columnconfigure(i,weight=1,uniform="cards")
            box=tk.Frame(row,bg=white,padx=13,pady=12)
            box.grid(row=0,column=i,sticky="ew",padx=(0,8 if i<3 else 0))
            tk.Label(box,text=title,bg=white,fg=muted).pack(anchor="w")
            value=tk.Label(box,bg=white,fg=teal if not i else ink,font=("Segoe UI",19,"bold"))
            value.pack(anchor="w")
            self.kpis.append(value)
        self.chart=tk.Canvas(self.panel,bg="#13243d",height=175,highlightthickness=0)
        self.chart.pack(fill="both",expand=True,pady=12)
        self.chart.bind("<Configure>",lambda _:self.refresh())
        self.compare=tk.Label(self.panel,bg=white,fg=ink,padx=15,pady=10,anchor="w",justify="left")
        self.compare.pack(fill="x")
        self.refresh()

    def toggle(self):
        self.live=not self.live
        if not self.live:
            self.disarm()
        self.due=0
        self.refresh()

    def window(self,n):
        self.period=n
        self.refresh()

    def refresh(self):
        if self.current!=6:
            return
        now=int(time.time()) if self.live or not self.latest else self.latest
        ids=sorted(set(range(len(self.cards))) | {r[0] for r in self.history.db.execute("SELECT DISTINCT card FROM samples WHERE t>?",(now-7200,))}) or [0]
        self.pick["values"]=[f"GPU {i}" for i in range(max(ids)+1)]
        self.index=min(self.index,max(ids))
        self.pick.current(self.index)
        self.pausebutton.config(text="暂停采集" if self.live else "继续采集")
        data=["—"]*4
        if self.index<len(self.cards):
            total,free=self.cards[self.index]
            data=[f"{(total-free)/max(total,1):.1%}",total-free,free,total]
        for k,v in zip(self.kpis,data):
            k.config(text=v)
        cv=self.chart
        cv.delete("all")
        w,h=cv.winfo_width(),cv.winfo_height()
        if w<140 or h<100:
            return
        n=self.period
        title=f"显存占用率    /    最近 {n//60} 分钟"
        cv.create_text(18,20,text=title,anchor="w",fill=white,font=(font,10,"bold"))
        status="暂停" if not self.live else ("采集不可用" if self.error else "采集中")
        cv.create_text(w-18,20,anchor="e",fill="#50e5c2",text=status+("   "+stamp(self.latest) if self.latest else ""))
        bottom=h-30
        for rate in [0,.5,1]:
            y=bottom-(bottom-46)*rate
            cv.create_text(48,y,anchor="e",text=f"{rate:.0%}",fill="#acbed5")
            cv.create_line(59,y,w-22,y,fill="#2a405b",dash=(3,4))
        for x,t in [(59,now-n),(w-22,now)]:
            cv.create_text(x,h-13,text=time.strftime("%H:%M:%S",time.localtime(t)),anchor="w" if x==59 else "e",fill="#acbed5")
        pts=self.history.points(self.index,now,n)
        last=None
        for t,used,total in pts:
            x=59+(w-81)*(1-(now-t)/n)
            y=bottom-(bottom-46)*used/max(total,1)
            if last and t-last[0]<=6:
                cv.create_line(*last[1:],x,y,fill="#50e5c2",width=2)
            last=t,x,y
        if last:
            cv.create_oval(x-4,y-4,x+4,y+4,fill="#50e5c2",outline=white)
        else:
            cv.create_text(w/2,h/2+10,text=self.error or "暂无采样",fill="#acbed5",width=w-110,justify="center")
        lines=[]
        for label,(count,avg,peak) in zip(["当前时段","前一时段"],self.history.stats(self.index,now,n)):
            lines.append(label+"     "+(f"平均  {avg:,.0f} MiB        峰值  {peak:,} MiB        {count} 个样本" if count else "尚无数据"))
        self.compare.config(text="\n".join(lines))

    def benchmarks(self):
        self.titlebar.config(text="性能对比")
        self.desc.config(text="Ollama 原生测速，最多 128 个 Token。默认比较最近两次，点选旧记录更换基准。")
        head=tk.Frame(self.panel,bg=white,pady=12)
        head.pack(fill="x")
        pick=ttk.Combobox(head,width=25,textvariable=self.model,state="readonly")
        pick.pack(side="left",padx=12)
        summary=tk.Label(self.panel,bg=white,fg=teal,anchor="w",pady=16,padx=12,justify="left")
        summary.pack(fill="x",pady=12)
        table=ttk.Treeview(self.panel,columns=("time","version","rate","load","total"),show="headings",selectmode="browse")
        for col,label,width in zip(table["columns"],["测试时间","Ollama","生成 tok/s","加载 ms","总耗时 s"],[160,95,115,110,100]):
            table.heading(col,text=label)
            table.column(col,width=width,anchor="center")
        scroll=ttk.Scrollbar(self.panel,command=table.yview)
        table.config(yscrollcommand=scroll.set)
        scroll.pack(side="right",fill="y")
        table.pack(fill="both",expand=True)
        rows=[]
        def diff(event=None):
            selection=table.selection()
            idx=int(selection[0]) if selection else 1
            if not idx or idx>=len(rows):
                summary.config(text="请选一条较早的记录作为基准。" if rows else "暂无记录。刷新模型列表，选择本地模型开始测试。")
                return
            a,b=rows[0],rows[idx]
            summary.config(text=f"最新测试相对 {stamp(b[0])}      速度 {a[3]/b[3]-1:+.1%}      加载 {a[4]-b[4]:+.0f} ms      耗时 {a[5]-b[5]:+.2f} s")
        def display(event=None):
            rows[:]=self.history.runs(self.model.get())
            table.delete(*table.get_children())
            for i,(t,m,v,s,l,d) in enumerate(rows):
                table.insert("","end",iid=str(i),values=(stamp(t),v,f"{s:.2f}",f"{l:.1f}",f"{d:.2f}"))
            if len(rows)>1:
                table.selection_set("1")
            diff()
            if len(rows)==1:
                summary.config(text="首条记录已保存，再测一次即可比较。")
        def loaded(names):
            values=sorted(set(names+self.history.models()))
            pick["values"]=values
            if self.model.get() not in values:
                self.model.set(values[0] if values else "")
            display()
        def save(result):
            self.history.save(result)
            self.model.set(result[1])
            display()
        def start():
            name=self.model.get()
            if name:
                self.run(lambda:metrics.benchmark(name),save)
            else:
                summary.config(text="请先刷新模型列表。")
        action(head,"刷新模型",lambda:self.run(lambda:[m["name"] for m in core.api("tags")["models"]],loaded))
        action(head,"开始测试",start)
        pick.bind("<<ComboboxSelected>>",display)
        table.bind("<<TreeviewSelect>>",diff)
        self.summary=summary
        loaded([])
