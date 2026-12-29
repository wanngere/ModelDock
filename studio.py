"""ModelDock workspace chrome and small, resolution-independent line icons."""
import os
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageDraw, ImageTk

from dashboard import font, ink, muted, teal, white
from portable import VERSION

PAPER = "#f2f6f8"
NAVY = "#101d32"
HOVER = "#1b304b"
SELECTED = "#17404d"
MINT = "#57e6cc"
LINE = "#dce5ee"
DIGITS = "Segoe UI" if os.name == "nt" else "DejaVu Sans"

# Paths use a 24 x 24 grid, with separate polylines for each stroke.
PATHS = {
    9: [(3,3,10,3,10,10,3,10,3,3), (14,3,21,3,21,10,14,10,14,3),
        (3,14,10,14,10,21,3,21,3,14), (14,14,21,14,21,21,14,21,14,14)],
    8: [(12,2,21,7,21,17,12,22,3,17,3,7,12,2), (3,7,12,12,21,7), (12,12,12,22)],
    6: [(5,5,19,5,19,19,5,19,5,5), (9,9,15,9,15,15,9,15,9,9)] +
       [(a,b,a+c,b+d) for i in (8,12,16) for a,b,c,d in [(i,2,0,3),(i,19,0,3),(2,i,3,0),(19,i,3,0)]],
    1: [(3,7,7,7),(11,7,21,7),(3,17,13,17),(17,17,21,17),(7,5,11,5,11,9,7,9,7,5),(13,15,17,15,17,19,13,19,13,15)],
    7: [(3,3,3,21,22,21),(8,17,8,12),(13,17,13,5),(18,17,18,9)],
    4: [(4,7,20,7,21,9,21,17,19,19,5,19,3,17,3,9,4,7),(12,3,12,7),(8,11,8,15),(16,11,16,15),(1,11,1,15),(23,11,23,15)],
    10: [(10,4,12,10,18,12,12,14,10,21,8,14,2,12,8,10,10,4),(19,2,19,8),(16,5,22,5),(19,17,19,21),(17,19,21,19)],
    0: [(2,12,7,12,10,4,14,20,17,12,22,12)],
    2: [(2,19,2,5,9,5,12,8,22,8,22,19,2,19),(2,10,22,10)],
    3: [(12,2,21,6,20,15,17,19,12,22,7,19,4,15,3,6,12,2),(8,12,11,15,16,9)],
    5: [(3,7,20,7,16,3),(21,17,4,17,8,21)],
    "ram": [(2,6,22,6,22,17,2,17,2,6),(7,10,7,13),(12,10,12,13),(17,10,17,13),(5,20,19,20)],
    "disk": [(2,14,6,5,18,5,22,14,22,19,2,19,2,14,22,14),(6,16.5,7,16.5)],
    "fold": [(2,4,22,4,22,20,2,20,2,4),(9,4,9,20)],
    "tray": [(3,13,3,20,21,20,21,13),(12,3,12,15),(7,10,12,15,17,10)],
    "go": [(4,12,20,12),(14,6,20,12,14,18)],
    "server": [(3,3,21,3,21,10,3,10,3,3),(3,14,21,14,21,21,3,21,3,14),(6,6.5,9,6.5),(6,17.5,9,17.5)],
    "refresh": [(20,4,20,10,14,10),(20,10,18,6,14,4,10,4,6,6,4,10,4,14,6,18,10,20,14,20,18,18,20,15)],
    "search": [(15,15,21,21)],
}


def icon(master, key, color, size=18):
    cache = master._root().__dict__.setdefault("_icons", {})
    token = key, color, size
    if token not in cache:
        im = Image.new("RGBA", (96, 96))
        pen = ImageDraw.Draw(im)
        if key == "logo":
            pen.polygon([(48,2),(91,25),(48,48),(5,25)], fill=MINT)
            pen.polygon([(5,34),(44,55),(44,94),(5,72)], fill="#27bcb2")
            pen.polygon([(52,55),(91,34),(91,72),(52,94)], fill="#729cff")
        else:
            if key == "search":
                pen.ellipse((13,13,67,67), outline=color, width=7)
            for path in PATHS[key]:
                pen.line([round(a*4) for a in path], fill=color, width=7, joint="curve")
        cache[token] = ImageTk.PhotoImage(im.resize((size, size), Image.Resampling.LANCZOS), master=master)
    return cache[token]


def surface(parent, color=white, border=LINE, pad=14):
    """A rounded panel with an inset, geometry-managed content area."""
    panel = tk.Canvas(parent, bg=parent.cget("bg"), bd=0, highlightthickness=0, width=1, height=1)
    panel.body = tk.Frame(panel, bg=color)
    panel.body.place(x=pad, y=pad, relwidth=1, relheight=1, width=-2*pad, height=-2*pad)

    def redraw(e):
        w, h, r = e.width-1, e.height-1, 13
        panel.delete("edge")
        panel.create_polygon(r,1,w-r,1,w,1,w,r,w,h-r,w,h,w-r,h,r,h,1,h,1,h-r,1,r,1,1,
                             smooth=True, fill=color, outline=border, tags="edge")
    panel.bind("<Configure>", redraw)
    return panel


GROUPS = (("工作区", (9, 8, 2)), ("资源管理", (6, 1, 7)), ("实验室", (4, 10)), ("工具", (0, 3, 5)))
ALIASES = ("诊断 服务 驱动 health", "调度 预算 释放 policy", "文件 查重 清理 library",
           "评分 offline", "智能体 mcp agent", "备份 恢复 rollback", "gpu vram 显卡",
           "速度 benchmark", "ollama lm studio llama 加载 卸载 测速", "首页 主页 cpu 内存 home",
           "领域 prompt 方案 评测 对照 tuner")


class Workspace:
    def setup_chrome(self, pages):
        self.names = [p[0] for p in pages]
        self.collapsed = self.winfo_screenwidth() < 1100
        self.sidebar = tk.Frame(self, bg=NAVY)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)
        self.draw_sidebar()
        self.sidebar.bind("<Configure>", self.fit_nav)
        self.bind("<Configure>", self.auto_fold, add="+")
        body = tk.Frame(self, bg=PAPER)
        body.pack(fill="both", expand=True, padx=22, pady=(15,18))
        head = tk.Frame(body, bg=PAPER)
        head.pack(fill="x")
        tk.Button(head, image=icon(head, "fold", muted, 20), bg=PAPER, bd=0, activebackground=LINE,
                  command=self.toggle_sidebar).pack(side="left", padx=(0,10))
        self.titlebar = tk.Label(head, bg=PAPER, fg=ink, font=(font,17,"bold"))
        self.titlebar.pack(side="left")
        self.jump = tk.Button(head, image=icon(head,"search", muted), compound="left", bg=white,
                              fg=muted, text="  查找功能        Ctrl K", bd=0, padx=12, pady=5,
                              font=(font,9), command=self.open_jump, activebackground=LINE, activeforeground=ink)
        self.jump.pack(side="right")
        self.bind("<Control-k>", self.open_jump)
        self.bind("<Control-b>", self.toggle_sidebar)
        self.bind("<MouseWheel>", self.scroll_workspace, add="+")
        self.bind("<Button-4>", self.scroll_workspace, add="+")
        self.bind("<Button-5>", self.scroll_workspace, add="+")
        self.desc = tk.Label(body, bg=PAPER, fg=muted, font=(font,9), anchor="w")
        self.desc.pack(fill="x", pady=(1,12))

        # Keep densely packed forms reachable on compact displays.
        holder = tk.Frame(body, bg=PAPER)
        holder.pack(fill="both", expand=True)
        self.view = tk.Canvas(holder, bg=PAPER, bd=0, highlightthickness=0, width=1, height=1)
        self.sx = ttk.Scrollbar(holder, orient="horizontal", command=self.view.xview)
        self.sy = ttk.Scrollbar(holder, command=self.view.yview)
        self.view.config(xscrollcommand=self.sx.set, yscrollcommand=self.sy.set)
        self.content = tk.Frame(self.view, bg=PAPER)
        self.window_id = self.view.create_window(0,0,window=self.content,anchor="nw")
        holder.bind("<Configure>", self.resize_page)
        return self.content

    def scroll_workspace(self,event):
        if not str(event.widget).startswith(str(self.content)):
            return
        if event.widget.winfo_class() in ("Text","Treeview","Listbox","TCombobox","TSpinbox"):
            return
        axis = self.view.xview_scroll if event.state & 1 else self.view.yview_scroll
        axis(-1 if event.num==4 or event.delta>0 else 1,"units")

    def resize_page(self, event=None):
        host = self.view.master
        w,h = host.winfo_width(), host.winfo_height()
        if w < 2 or h < 2:
            return
        page = getattr(self,"current",9)
        min_w,min_h = {9:(765,595),10:(1010,695),1:(895,480),2:(875,480),4:(850,540),
                       5:(800,510)}.get(page,(775,465))
        y = h < min_h
        x = w - (self.sy.winfo_reqwidth() if y else 0) < min_w
        if x:
            h -= self.sx.winfo_reqheight()
            y = h < min_h
        if y:
            w -= self.sy.winfo_reqwidth()
        if x:
            self.sx.place(x=0,y=h,width=w)
        else:
            self.sx.place_forget()
        if y:
            self.sy.place(x=w,y=0,height=h)
        else:
            self.sy.place_forget()
        self.view.place(x=0,y=0,width=w,height=h)
        w,h = max(w,min_w),max(h,min_h)
        self.view.itemconfigure(self.window_id, width=w, height=h)
        self.view.configure(scrollregion=(0,0,w,h))

    def draw_sidebar(self):
        bar = self.sidebar
        for widget in bar.winfo_children():
            widget.destroy()
        small = self.collapsed
        bar.config(width=66 if small else 194)
        brand = tk.Frame(bar,bg=NAVY)
        brand.pack(fill="x",pady=(16,12))
        tk.Label(brand, image=icon(bar,"logo",white,32), bg=NAVY).pack(side="left",padx=(15,6))
        if not small:
            tk.Label(brand,text="ModelDock",font=(DIGITS,15,"bold"),fg=white,bg=NAVY).pack(side="left")
        if not small:
            tk.Label(bar, text=f"LOCAL AI     /     v{VERSION}", font=(DIGITS,8), fg="#91aac5",
                     bg=NAVY).pack(side="bottom",pady=(8,13))
        tk.Button(bar, image=icon(bar,"tray","#c4d4eb"), compound="left", bg=HOVER, fg=white, bd=0,
                  text="" if small else "    转入后台", pady=6, command=self.background).pack(
                      side="bottom", fill="x", padx=12, pady=(5,10 if small else 0))
        self.tabs = []
        for group, indices in GROUPS:
            if small:
                tk.Frame(bar, bg="#263951", height=1).pack(fill="x",padx=14,pady=6)
            else:
                section = tk.Frame(bar,bg=NAVY)
                section.pack(fill="x",padx=20,pady=(7,3))
                tk.Label(section,text=group,font=(font,9),fg="#94aac6",bg=NAVY).pack(side="left")
                tk.Frame(section,height=1,bg="#293950").pack(side="left",fill="x",expand=True,padx=(10,0))
            for i in indices:
                b = tk.Button(bar, anchor="center" if small else "w", bd=0, bg=NAVY,
                              text="" if small else "    "+self.names[i], compound="left",
                              padx=0 if small else 12, pady=6, activebackground=SELECTED,activeforeground=MINT,
                              font=(font,10), command=lambda i=i:self.page(i))
                b.pack(fill="x",padx=10,pady=1,ipady=7 if small else 0)
                b.bind("<Enter>",lambda e,i=i:self.nav_hover(e.widget,i))
                b.bind("<Leave>",lambda e:self.nav_leave())
                self.tabs.append((i,b))
        self.sync_nav(getattr(self,"current",9))
        self.fit_nav()

    def auto_fold(self, event):
        if event.widget is self and not getattr(self, "manual_nav", False):
            if self.collapsed != (event.width < 1100):
                self.collapsed = event.width < 1100
                self.draw_sidebar()

    def fit_nav(self, event=None):
        height = self.sidebar.winfo_height()
        padding = max(1,min(9,(height-(395 if self.collapsed else 548))//22))
        for i,b in self.tabs:
            b.configure(pady=padding)

    def nav_hover(self, button, i):
        if self.current != i:
            button.configure(bg=HOVER)
        if self.collapsed:
            if getattr(self, "nav_tip", None):
                self.nav_tip.destroy()
            self.nav_tip = tk.Label(self,text=self.names[i],bg=NAVY,fg=white,padx=10,pady=5)
            self.nav_tip.place(x=64,y=button.winfo_y())

    def nav_leave(self):
        if getattr(self,"nav_tip",None):
            self.nav_tip.destroy()
            self.nav_tip = None
        self.sync_nav(self.current)

    def sync_nav(self, page):
        if getattr(self, "nav_tip", None):
            self.nav_tip.destroy()
            self.nav_tip = None
        for i,b in self.tabs:
            fg = MINT if page==i else "#c7d5e9"
            b.configure(bg=SELECTED if page==i else NAVY, fg=fg, image=icon(b,i,fg,19))

    def toggle_sidebar(self, event=None):
        self.nav_leave()
        self.manual_nav = True
        self.collapsed = not self.collapsed
        self.draw_sidebar()
        return "break"

    def open_jump(self, event=None):
        if self.busy:
            self.bell()
            return "break"
        win = tk.Toplevel(self)
        win.title("快速跳转")
        win.transient(self)
        win.configure(bg=white,padx=14,pady=14,highlightbackground=LINE,highlightthickness=1)
        tk.Label(win,text="   快速跳转",image=icon(win,"search",teal),compound="left",
                 fg=ink,bg=white,font=(font,11,"bold")).pack(anchor="w",pady=(0,10))
        x = max(0, self.winfo_rootx()+(self.winfo_width()-400)//2)
        y = max(0, self.winfo_rooty()+90)
        win.geometry(f"400x400+{x}+{y}")
        term = tk.StringVar(win)
        win.query = term
        query = ttk.Entry(win, textvariable=term, font=(font,12))
        query.pack(fill="x")
        results = tk.Listbox(win, bd=0, highlightthickness=0, bg=white, fg=ink, activestyle="none",
                             selectbackground="#dcf6ef",selectforeground=teal,exportselection=False,
                             font=(font,11))
        results.pack(fill="both",expand=True,pady=9)
        tk.Label(win,text="输入功能名或关键词      ↑ ↓ 选择      Enter 打开      Esc 关闭",
                 bg=white,fg=muted,font=(font,9)).pack()
        matches = []
        def refresh(*_):
            needle = query.get().strip().lower()
            results.delete(0,"end")
            matches[:] = [i for i,_ in self.tabs if needle in (self.names[i]+" "+ALIASES[i]).lower()]
            for i in matches:
                results.insert("end","  "+self.names[i])
            if matches:
                results.selection_set(0)
            else:
                results.insert("end","  未找到相关功能")
        def move(step):
            if matches:
                pos = ((results.curselection() or (0,))[0]+step)%len(matches)
                results.selection_clear(0,"end")
                results.selection_set(pos)
                results.see(pos)
            return "break"
        def select(e):
            if matches and results.curselection():
                target = matches[results.curselection()[0]]
                win.destroy()
                if target != self.current:
                    self.page(target)
        term.trace_add("write",refresh)
        query.bind("<Up>",lambda e:move(-1))
        query.bind("<Down>",lambda e:move(1))
        def click(e):
            box = results.bbox(results.nearest(e.y))
            if box and box[1] <= e.y < box[1]+box[3]:
                select(e)
        results.bind("<ButtonRelease-1>",click)
        win.bind("<Return>",select)
        win.bind("<Escape>",lambda e:win.destroy())
        refresh()
        win.update_idletasks()
        win.grab_set()
        query.focus_set()
        return "break"
