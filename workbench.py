"""Shared visual styles and the resource home screen."""
from collections import deque
from pathlib import Path
from math import ceil
import time
import json
import tkinter as tk
from tkinter import ttk
import psutil

from dashboard import ink, muted, teal, white, font, stamp
from engines import discover, PORTS

from studio import PAPER, DIGITS, icon, surface, LINE
from PIL import Image, ImageDraw, ImageTk

BLUE = "#3469dc"
NIGHT = "#13243d"
SERIES = [("CPU","#77aaff"), ("内存","#43e4c1"), ("显存","#ffbf75")]


def style_ui(root):
    s = ttk.Style(root)
    s.theme_use("clam")
    s.configure(".",font=(font,10),background=PAPER,foreground=ink,bordercolor=LINE)
    s.configure("Treeview",rowheight=34,background=white,fieldbackground=white,
                borderwidth=0,foreground=ink,lightcolor=white,darkcolor=white)
    s.map("Treeview",background=[("selected","#d7f3ec")],foreground=[("selected","#005b50")])
    s.configure("Treeview.Heading",background="#e6edf6",foreground="#415774",padding=(7,7),
                font=(font,9,"bold"),relief="flat",lightcolor="#e6edf6",darkcolor="#e6edf6")
    s.map("Treeview.Heading",background=[("active","#dce6f1")])
    s.configure("TButton",background="#e9eff6",foreground="#274462",padding=(10,5),width=0,
                font=(font,9),borderwidth=0,relief="flat")
    s.map("TButton",background=[("pressed","#c0d9e5"),("active","#d4e4f3")],
          foreground=[("disabled","#8597aa")])
    s.configure("Accent.TButton",background=teal,foreground=white)
    s.map("Accent.TButton",background=[("active","#05685e")])
    s.configure("Danger.TButton",foreground="#b0394e",background="#fceef1")
    s.map("Danger.TButton",background=[("active","#fadce3")])
    s.configure("TNotebook",borderwidth=0,tabmargins=0)
    s.configure("TNotebook.Tab",expand=(0,0,0,0),padding=(12,7),background="#e5ebf1",borderwidth=0,font=(font,9,"bold"),
                lightcolor=PAPER,darkcolor=PAPER)
    s.map("TNotebook.Tab",padding=[("selected",(12,7))],expand=[("selected",(0,0,0,0))],foreground=[("selected",white)],background=[("selected",teal),("active","#d2e9e9")])
    for name in ("TEntry","TCombobox","TSpinbox"):
        s.configure(name,padding=5,fieldbackground=white,lightcolor=white,darkcolor=white,
                    bordercolor="#cddae8",arrowcolor=muted,background="#ecf2f7")
        s.map(name,fieldbackground=[("readonly","#f5f8fb")],bordercolor=[("focus",teal)],
              selectbackground=[("readonly","#edf4fb")],selectforeground=[("readonly",ink)])
    s.configure("TScrollbar",background="#becde0",troughcolor="#f2f6fa",gripcount=0,
                arrowsize=11,arrowcolor="#566c83",lightcolor=LINE,darkcolor=LINE,borderwidth=0)
    s.map("TScrollbar",background=[("active","#98b0cb")])
    for option,value in {"Checkbutton.highlightThickness":0,"Radiobutton.highlightThickness":0,
                         "Checkbutton.foreground":ink,"Radiobutton.foreground":ink,
                         "Button.cursor":"hand2","Button.highlightThickness":0,
                         "Button.activeBackground":"#135d65","Button.activeForeground":white,
                         "Text.relief":"flat","Text.highlightThickness":1,"Text.highlightColor":teal,
                         "Text.highlightBackground":LINE,"Text.padX":7,"Text.padY":6,
                         "Text.foreground":ink,"Text.background":"#f8fafc","Text.borderWidth":0}.items():
        root.option_add("*"+option,value)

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
        self.desc.config(text="本机资源每 2 秒采样  ·  推理服务每 15 秒检查一次")
        cards = tk.Frame(self.panel, bg=PAPER, height=132)
        cards.pack(fill="x")
        cards.grid_propagate(False)
        cards.rowconfigure(0, weight=1)
        self.values, self.gauges = [], []
        stats = [("CPU 使用率", 0, BLUE), ("系统内存", "ram", teal),
                 ("显存占用", 6, "#bf6517"), ("用户盘空间", "disk", "#7752cc")]
        for i,(title, key, color) in enumerate(stats):
            cards.columnconfigure(i,weight=1,uniform="sys")
            card = surface(cards)
            card.grid(row=0,column=i,sticky="nsew",padx=(0,12 if i<3 else 0))
            box = card.body
            header = tk.Frame(box,bg=white)
            header.pack(fill="x")
            text(header,title,muted,10,True).pack(side="left")
            tk.Label(header,image=icon(box,key,color,21),bg=white,bd=0).pack(side="right")
            value = tk.Label(box,bg=white,fg=ink,font=(DIGITS,21,"bold"),bd=0)
            value.pack(anchor="w",pady=(4,0))
            gauge = tk.Canvas(box,height=5,bd=0,highlightthickness=0,bg="#eaf0f6")
            gauge.pack(side="bottom",fill="x")
            gauge.fill = color
            gauge.percent = 0
            gauge.bind("<Configure>",lambda e:self.paint_meter(e.widget))
            detail = text(box,"等待采样",muted,9)
            detail.pack(anchor="w")
            self.values.append((value,detail))
            self.gauges.append(gauge)

        main = tk.Frame(self.panel,bg=PAPER)
        main.pack(fill="both",expand=True,pady=13)
        right = surface(main)
        right.config(width=274)
        right.pack(side="right",fill="y",padx=(13,0))
        services = right.body
        top = tk.Frame(services,bg=white)
        top.pack(fill="x")
        text(top,"本机服务",ink,12,True).pack(side="left")
        tk.Button(top,image=icon(top,"refresh",teal),bg=white,bd=0,command=self.refresh_services,
                  activebackground=LINE).pack(side="right")
        self.scan_time = text(services,"检查服务中…",muted,9)
        self.scan_time.pack(anchor="w",pady=(0,4))
        footer = tk.Frame(services,bg=white)
        footer.pack(side="bottom",fill="x")
        tk.Frame(footer,height=1,bg=LINE).pack(fill="x",pady=7)
        self.link(footer,"Agent 测试",4)
        latest = self.history.db.execute("SELECT report FROM agent_reports ORDER BY id DESC LIMIT 1").fetchone()
        if latest:
            report = json.loads(latest[0])
            text(footer,f"{report['score']} / 100  ·  {report['model'][:16]}",teal,9).pack(anchor="w")
        else:
            text(footer,"暂无评分，运行测试后在此查看",muted,9).pack(anchor="w")
        self.badges = {}
        for b in PORTS:
            line = tk.Frame(services,bg=white)
            line.pack(fill="both",expand=True)
            tk.Label(line,image=icon(line,"server","#54749c",20),bg="#edf3fa",
                     width=30,height=30).pack(side="left",padx=(0,6))
            meta = tk.Frame(line,bg=white)
            meta.pack(side="left")
            text(meta,b,ink,10,True,bd=0).pack(anchor="w")
            text(meta,"端口 "+self.ports[b].get(),muted,8,bd=0).pack(anchor="w")
            lab = text(line,"检查中",muted,9,padx=6,pady=2)
            lab.pack(side="right")
            self.badges[b] = lab

        chart = surface(main, NIGHT, NIGHT, 17)
        chart.pack(fill="both",expand=True)
        top = tk.Frame(chart.body,bg=NIGHT)
        top.pack(fill="x")
        text(top,"资源趋势",white,12,True).pack(side="left")
        self.ranges = {}
        for sec in (120,60,30):
            button = tk.Button(top,text=f"{sec} s",bd=0,font=(DIGITS,9),padx=8,pady=4,
                               command=lambda n=sec:self.select_span(n), activebackground="#29455f")
            button.pack(side="right",padx=1)
            self.ranges[sec] = button
        legend = tk.Frame(chart.body,bg=NIGHT)
        legend.pack(fill="x",pady=(7,0))
        for title,color in SERIES:
            text(legend,"●  "+title,color,9).pack(side="left",padx=(0,16))
        self.graph = tk.Canvas(chart.body,bg=NIGHT,highlightthickness=0,width=100,height=80)
        self.graph.pack(fill="both",expand=True)
        self.graph.bind("<Configure>",lambda _:self.plot())
        self.graph.bind("<Motion>", self.inspect_trend)
        self.graph.bind("<Leave>",lambda e:self.graph.delete("cursor"))
        self.select_span(getattr(self,"span",30))

        row = surface(self.panel,pad=10)
        row.config(height=50)
        row.pack(fill="x")
        self.link(row.body,"调度与预算",1,side="right")
        self.quick_info = text(row.body,"",ink,9,anchor="w",padx=4)
        self.quick_info.pack(side="left",fill="x",expand=True)
        links = tk.Frame(self.panel,bg=PAPER,height=82)
        links.pack(fill="x",pady=(13,0))
        links.grid_propagate(False)
        links.rowconfigure(0,weight=1)
        for i,(name,page,hint,color,bg) in enumerate([
                ("模型中心",8,"加载、卸载与测速",BLUE,"#eaf1ff"),
                ("能力优化",10,"编辑方案与对照评测","#7652c8","#f2edff"),
                ("部署诊断",0,"检查驱动与服务",teal,"#ddf7f2")]):
            links.columnconfigure(i,weight=1,uniform="quick")
            link = surface(links)
            link.grid(row=0,column=i,sticky="nsew",padx=(0,12 if i<2 else 0))
            body = link.body
            tk.Label(body,image=icon(body,page,color,23),bg=bg,width=41,height=41).pack(side="left",padx=(0,10))
            tk.Label(body,image=icon(body,"go",muted),bg=white).pack(side="right")
            text(body,name,ink,10,True).pack(anchor="w")
            text(body,hint,muted,9).pack(anchor="w")
            link.configure(takefocus=True)
            link.bind("<Return>",lambda e,p=page:self.page(p))
            for widget in [link,body,*body.winfo_children()]:
                widget.config(cursor="hand2")
                widget.bind("<Button-1>",lambda e,p=page:self.page(p))
                widget.bind("<Enter>",lambda e,l=link:l.itemconfigure("edge",outline=teal))
                widget.bind("<Leave>",lambda e,l=link:l.itemconfigure("edge",outline=LINE))
            link.bind("<FocusIn>",lambda e:e.widget.itemconfigure("edge",outline=teal))
            link.bind("<FocusOut>",lambda e:e.widget.itemconfigure("edge",outline=LINE))
        if self.home_ports != {k:v.get().strip() for k,v in self.ports.items()}:
            self.home_status = None
        self.sys_due = self.server_due = 0
        self.update_home()

    def link(self, parent, name, page, side="top"):
        tk.Button(parent,text=name+"   ",font=(font,10,"bold"),fg=teal,bg=white,bd=0,
                  image=icon(parent,"go",teal,16),compound="right",padx=2,
                  activebackground="#e6f7f4",activeforeground=teal,
                  command=lambda:self.page(page)).pack(side=side,anchor="w")

    def refresh_services(self):
        if not self.server_future:
            self.home_status = None
            self.server_due = 0
            self.scan_time.config(text="检查服务中…")
            self.update_home()

    @staticmethod
    def paint_meter(gauge):
        gauge.delete("all")
        if gauge.percent:
            gauge.create_rectangle(0,0,max(2,gauge.winfo_width()*gauge.percent/100),6,
                                   fill=gauge.fill,outline="")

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
            except Exception:
                self.home_status=None
                self.scan_time.config(text="服务检查异常")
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
                    "未启动" if "未启动" in status else "连接异常"),fg=teal if ok else muted,bg="#e0f8f0" if ok else "#eef3f8")
            self.scan_time.config(text="最近检查  "+self.home_stamp[-8:])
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
        for gauge,percent in zip(self.gauges,(cpu if self.cpu_ready else None,ram.percent,gpu,disk.percent)):
            gauge.percent = percent
            self.paint_meter(gauge)
        self.trends.append((time.time(),cpu if self.cpu_ready else None,ram.percent,gpu))
        self.cpu_ready=True
        self.quick_info.config(text=f"基础预留  {self.policy.base:,} MiB       应用预算  {len(self.policy.budgets)} 项       "
            f"保护  {len(self.policy.protected)} 项       自动释放  {len(self.armed)} 项")
        self.plot()

    def select_span(self, seconds):
        self.span = seconds
        for n,button in self.ranges.items():
            button.config(bg="#25455e" if seconds==n else NIGHT,fg=white if seconds==n else "#a6b9d1")
        self.plot()

    def plot(self):
        if self.current != 9:
            return
        c = self.graph
        c.delete("all")
        self.samples = []
        w, h = c.winfo_width()-10, c.winfo_height()-26
        if w < 100 or h < 45:
            return
        x0, y0 = 46, 18
        end = self.trends[-1][0] if self.trends else time.time()
        for pt in self.trends:
            age = end-pt[0]
            if 0 <= age <= self.span:
                self.samples.append((w-(w-x0)*age/self.span,pt))
        # The y-axis always starts at zero. Use 20-point increments for the
        # upper bound so small variations remain legible when usage is low.
        peak = max((v for _,pt in self.samples for v in pt[1:] if v is not None),default=0)
        ceiling = min(100,max(20,20*ceil(peak/20)))
        for v in range(0,ceiling+1,ceiling//4):
            y = h-(h-y0)*v/ceiling
            c.create_line(x0,y,w,y,fill="#2a405b",dash=(3,4))
            c.create_text(x0-9,y,anchor="e",text=f"{v}%",fill="#9fb6d0",font=(DIGITS,8))
        for i in range(6):
            x = x0+(w-x0)*i/5
            c.create_text(x,h+16,text="现在" if i==5 else f"-{self.span*(5-i)//5}s",
                          anchor="w" if i==0 else "e" if i==5 else "center",fill="#a1b6cf",font=(font,8))
        # Keep missing data as gaps. Never interpolate across a pause.
        area = Image.new("RGB",(w+1,h+1),NIGHT)
        ramp = Image.new("L",(1,h+1))
        ramp.putdata([int(105*(1-y/h)**0.65) for y in range(h+1)])
        gradient = ramp.resize(area.size)
        for j,(_,color) in enumerate(SERIES,1):
            layer = Image.new("L",area.size)
            draw = ImageDraw.Draw(layer)
            prior = None
            for x,pt in self.samples:
                if pt[j] is None:
                    prior = None
                    continue
                y = h-(h-y0)*pt[j]/ceiling
                if prior and pt[0]-prior[0] < 5:
                    draw.polygon([(prior[1],h), prior[1:], (x,y), (x,h)],fill=255)
                    c.create_line(*prior[1:],x,y,fill=color,width=2,capstyle="round")
                prior = (pt[0],x,y)
            if prior:
                c.create_oval(x-6,y-6,x+6,y+6,fill=NIGHT,outline=color)
                c.create_oval(x-3,y-3,x+3,y+3,fill=color,outline="")
            layer.paste(gradient,(0,0),layer)
            area.paste(color,(0,0,w+1,h+1),layer)
        c.area = ImageTk.PhotoImage(area,master=c)
        c.tag_lower(c.create_image(0,0,image=c.area,anchor="nw"))
        if len(self.samples)<2:
            c.create_text((x0+w)/2,(y0+h)/2,text="正在采集资源数据…",fill="#a1b6cf",font=(font,10))

    def inspect_trend(self,event):
        c = self.graph
        c.delete("cursor")
        if not self.samples:
            return
        x,pt = min(self.samples,key=lambda item:abs(item[0]-event.x))
        if abs(x-event.x) > max(16,c.winfo_width()*2/self.span):
            return
        c.create_line(x,14,x,c.winfo_height()-26,fill="#a4bad0",dash=(2,3),tags="cursor")
        left = x+10 if x < c.winfo_width()-148 else x-136
        c.create_rectangle(left,8,left+126,106,fill="#263d58",outline="#58718b",tags="cursor")
        c.create_text(left+10,23,text=time.strftime("%H:%M:%S",time.localtime(pt[0])),
                      font=(DIGITS,9,"bold"),fill=white,anchor="w",tags="cursor")
        for j,(label,color) in enumerate(SERIES,1):
            y = 24+21*j
            value = "—" if pt[j] is None else f"{pt[j]:.1f}%"
            c.create_text(left+10,y,text=label,fill=color,font=(font,9),anchor="w",tags="cursor")
            c.create_text(left+115,y,text=value,fill=white,font=(DIGITS,9),anchor="e",tags="cursor")
