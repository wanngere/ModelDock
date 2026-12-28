import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from concurrent.futures import ThreadPoolExecutor
import core as c
from dashboard import Dashboard
from hub import Hub

navy, paper, ink, teal = "#132536", "#f2f6f8", "#183246", "#00766c"
font = "Microsoft YaHei UI"
pages = [
    ("部署诊断", "检查本机服务、显卡与驻留模型，定位推理变慢的可能原因。"),
    ("显存调度", "为下一个任务预留空间。规划仅支持单张 NVIDIA 显卡。"),
    ("模型文件", "扫描 Ollama、LM Studio、Hugging Face 和 ComfyUI 默认目录。"),
    ("离线验收", "先验证模型文件，再断开外部网络，保留本机回环连接进行推理。"),
    ("Agent 测试", "发送两个固定测试请求，检查结构化输出和模拟工具参数。"),
    ("迁移复现", "备份整个 Ollama 模型库与版本信息。恢复到新目录，不覆盖原库。")]


pages.extend([("实时显存",""),("性能对比",""),("模型中心","")])

class Dock(Hub, Dashboard, tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ModelDock   /   本地模型工作台")
        self.geometry("1100x740")
        self.minsize(900, 620)
        self.configure(bg=paper)
        self.option_add("*Font", (font, 10))
        self.pool = ThreadPoolExecutor(1)
        self.busy = False
        self.model = tk.StringVar()
        self.goal = tk.StringVar(value="4096")
        self.protect = tk.StringVar()
        bar = tk.Frame(self, bg=navy, width=198)
        bar.pack(side="left", fill="y")
        bar.pack_propagate(False)
        tk.Label(bar, text="ModelDock", font=("Segoe UI",19,"bold"), bg=navy, fg="white").pack(pady=(32,4))
        tk.Label(bar, text="WORKSPACE    /    0.3", bg=navy, fg="#70decb").pack(pady=(0,16))
        self.tabs = []
        for j,i in enumerate([8,6,7,0,1,2,3,4,5]):
            name=pages[i][0]
            b = tk.Button(bar,text=f"  0{j+1}     {name}",anchor="w",relief="flat",bd=0,
                          bg=navy,fg="white",pady=5,command=lambda i=i:self.page(i))
            b.pack(fill="x", padx=10,pady=2)
            self.tabs.append((i,b))
        tk.Label(bar,text="127.0.0.1   /   LOCAL",bg=navy,fg="#adc0cd").pack(side="bottom",pady=26)
        tk.Button(bar,text="转入后台",bg="#254052",fg="white",bd=0,pady=8,command=self.background).pack(side="bottom",fill="x",padx=14)
        body = tk.Frame(self,bg=paper)
        body.pack(fill="both",expand=True,padx=28,pady=24)
        self.titlebar = tk.Label(body,bg=paper,fg=ink,font=(font,19,"bold"))
        self.titlebar.pack(anchor="w")
        self.desc = tk.Label(body,bg=paper,fg="#426075")
        self.desc.pack(anchor="w",pady=(5,19))
        self.panel=tk.Frame(body,bg=paper)
        self.legacy=tk.Frame(body,bg=paper)
        body=self.legacy
        self.box = tk.Frame(body,bg="white",padx=16,pady=14)
        self.box.pack(fill="x")
        row = tk.Frame(body,bg=paper)
        row.pack(fill="x",pady=(19,8))
        self.status = tk.Label(row,bg=paper,fg=teal)
        self.status.pack(side="left")
        ttk.Button(row,text="保存报告",command=self.save).pack(side="right")
        self.out = ScrolledText(body,wrap="word",relief="flat",bg="white",fg=ink,padx=16,pady=14,
                                font=(font,11),spacing3=6)
        self.out.pack(fill="both",expand=True)
        self.protocol("WM_DELETE_WINDOW",self.close)
        self.current=0
        ttk.Style().configure("Treeview",rowheight=32,background="white",foreground=ink)
        self.start_monitor()
        self.page(8)

    def close(self):
        if self.busy:
            messagebox.showinfo("任务执行中","请等待任务结束后再退出。")
        else:
            if self.tray:
                self.tray.stop()
            self.sensor.shutdown(wait=True)
            self.history.db.close()
            self.after_cancel(self.tick_job)
            self.pool.shutdown(wait=True)
            self.destroy()

    def show(self, text, state="已完成"):
        if self.current==8:
            self.feedback.set("正在请求本机服务…" if state.startswith("正在") else text[:95])
            return
        if self.current==7:
            self.summary.config(text=state+"   "+text[:110],wraplength=630)
            return
        self.status.config(text=state)
        self.out.config(state="normal")
        self.out.delete("1.0","end")
        self.out.insert("end",text)
        self.out.config(state="disabled")

    def save(self):
        p = filedialog.asksaveasfilename(defaultextension=".txt")
        if p:
            c.Path(p).write_text(self.out.get("1.0","end"),encoding="utf8")

    def run(self, fn, done=None):
        if self.busy:
            return
        self.busy = True
        self.show("大文件校验和首次模型加载可能需要几分钟。","正在运行…")
        task = self.pool.submit(fn)
        def poll():
            if not task.done():
                self.after(100,poll)
                return
            self.busy = False
            try:
                (done or self.show)(task.result())
            except Exception as e:
                self.show(str(e) or type(e).__name__, "未完成 · 请检查提示")
        poll()

    def page(self, i):
        if self.busy:
            return
        for j,b in self.tabs:
            b.config(bg=teal if i==j else navy)
        self.current=i
        for child in self.panel.winfo_children():
            child.destroy()
        self.panel.pack_forget()
        self.legacy.pack_forget()
        if i>=6:
            self.panel.pack(fill="both",expand=True)
            if i==8:
                return self.runtime_page()
            return self.monitor_page() if i==6 else self.benchmarks()
        self.legacy.pack(fill="both",expand=True)
        for widget in self.box.winfo_children():
            widget.destroy()
        self.titlebar.config(text=pages[i][0])
        self.desc.config(text=pages[i][1])
        self.show(["点击「开始诊断」获取本机数据。","保护名单填写完整模型名，用英文逗号隔开。\n当前任务无法可靠识别，请先确认模型空闲。",
                   "快速扫描仅筛选大小相同的候选。深度查重将读取候选文件计算 SHA-256，不删除文件。",
                   "请刷新并选择本地模型。推理测试会加载模型，请自行先断网。",
                   "请刷新并选择本地对话模型。测试不会执行真实工具，也不读取聊天记录。",
                   f"当前源目录\n{c.STORE}\n\n迁移前请暂停下载。备份包含模型中的自定义提示词，分享前请核对权限。"][i],"就绪")
        def button(label, fn):
            tk.Button(self.box,text=label,command=fn,bg=teal,fg="white",bd=0,padx=13,pady=8).pack(side="left",padx=4)
        def entry(label, var, width):
            tk.Label(self.box,text=label,bg="white",fg=ink).pack(side="left")
            ttk.Entry(self.box,textvariable=var,width=width).pack(side="left",padx=6)
        if i==0:
            button("开始诊断",lambda:self.run(c.diagnose))
        if i==1:
            entry("空闲目标 MiB",self.goal,7)
            entry("保护名单",self.protect,20)
            button("生成计划",self.plan)
        if i==2:
            button("快速扫描",lambda:self.run(c.inventory))
            button("深度查重",lambda:self.run(lambda:c.inventory(deep=True)))
            button("追加目录并查重",self.extra)
        if i in (3,4):
            combo = ttk.Combobox(self.box,textvariable=self.model,width=23)
            combo.pack(side="left")
            def loaded(names):
                combo["values"] = names
                self.model.set(names[0] if names else "")
                self.show("\n".join(names) or "模型列表为空。")
            button("刷新",lambda:self.run(lambda:[m["name"] for m in c.api("tags")["models"]],loaded))
            def test(fn):
                name = self.model.get().strip()
                if name:
                    self.run(lambda:fn(name))
                else:
                    self.show("请先刷新模型列表。","等待选择")
            if i==3:
                button("校验文件",lambda:test(c.offline))
                button("校验并推理",lambda:test(lambda n:c.offline(n,True)))
            else:
                button("运行测试",lambda:test(c.agent))
        if i==5:
            button("备份模型库",lambda:self.move(False))
            button("从备份恢复",lambda:self.move(True))

    def extra(self):
        directory = filedialog.askdirectory()
        if directory:
            self.run(lambda:c.inventory(directory,True))

    def plan(self):
        goal = self.goal.get()
        keep = {x.strip() for x in self.protect.get().split(",")}
        def confirm(items):
            if not items:
                self.show("当前可用显存已满足目标。")
                return
            msg = "\n".join(f"{name}   预计释放 {size} MiB" for size,name in items)
            self.show(msg,"调度计划")
            if messagebox.askyesno("确认卸载",msg+"\n\n可能影响运行中的请求。确认这些模型空闲并从内存卸载？",default="no"):
                self.run(lambda:c.release(int(goal),keep,items))
        self.run(lambda:c.schedule(int(goal),keep),confirm)

    def move(self, restore):
        src = filedialog.askdirectory(title="选择 ModelDock-backup 目录") if restore else c.STORE
        if not src:
            return
        parent = filedialog.askdirectory(title="选择新目录的上级文件夹")
        if not parent:
            return
        def confirm(data):
            names, _, dest, size = data
            msg = f"目标  {dest}\n{len(names)} 个模型   {size/1024**3:.2f} GiB"
            self.show(msg+"\n"+"\n".join(names),"迁移计划")
            if messagebox.askyesno("确认复制", msg+"\n开始复制并验证？",default="no"):
                self.run(lambda:c.transfer(src,parent,restore,data))
        self.run(lambda:c.transfer(src,parent,restore),confirm)


if __name__ == "__main__":
    import sys
    dock=Dock()
    if "--smoke-test" in sys.argv:
        for i in range(len(pages)):
            dock.page(i)
            dock.update()
        dock.page(6)
        if "--tray-test" in sys.argv:
            dock.after(250,dock.background)
            def restore():
                print("tray visible",bool(dock.tray and dock.tray.visible),dock.state(),flush=True)
                dock.events.put("show")
            dock.after(3000,restore)
            dock.after(4000,lambda:print("restored",dock.state(),flush=True))
            dock.after(4500,dock.close)
        else:
            dock.after(2200,dock.close)
    dock.mainloop()
    if "--smoke-test" in sys.argv:
        print("ModelDock smoke OK")
