import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from concurrent.futures import ThreadPoolExecutor
import core as c
from portable import VERSION
from dashboard import Dashboard, font
from hub import Hub
from engines import PORTS
from policy_ui import Policies
from lab_ui import Lab
from migration_ui import Migration
from health_ui import HealthUI
from library_ui import LibraryUI
from tuner_ui import TunerUI
from workbench import Overview, style_ui

navy, paper, ink, teal = "#132536", "#f2f6f8", "#183246", "#00766c"
pages = [
    ("部署诊断", "检查本机服务、显卡与驻留模型，定位推理变慢的可能原因。"),
    ("显存调度", "为下一个任务预留空间。规划仅支持单张 NVIDIA 显卡。"),
    ("模型文件", "扫描 Ollama、LM Studio、Hugging Face 和 ComfyUI 默认目录。"),
    ("离线验收", "先验证模型文件，再断开外部网络，保留本机回环连接进行推理。"),
    ("Agent 测试", "多轮调用与 MCP 服务检查。"),
    ("迁移复现", "备份整个 Ollama 模型库与版本信息。恢复到新目录，不覆盖原库。")]


pages.extend([("实时显存",""),("性能对比",""),("模型中心",""),("资源总览",""),
              ("能力优化","免训练领域适配、隔离评测与交付回归。")])

class Dock(TunerUI, LibraryUI, HealthUI, Migration, Lab, Overview, Policies, Hub, Dashboard, tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ModelDock   /   本地模型工作台")
        self.geometry("1140x770")
        self.minsize(900, 620)
        self.configure(bg=paper)
        self.option_add("*Font", (font, 10))
        style_ui(self)
        self.pool = ThreadPoolExecutor(1)
        self.busy = False
        self.model = tk.StringVar()
        self.ports={b:tk.StringVar(value=str(p)) for b,p in PORTS.items()}
        self.inventory=([],["等待刷新"])
        bar = tk.Frame(self, bg=navy, width=198)
        bar.pack(side="left", fill="y")
        bar.pack_propagate(False)
        tk.Label(bar, text="ModelDock", font=("Segoe UI",19,"bold"), bg=navy, fg="white").pack(pady=(20,2))
        tk.Label(bar, text=f"LOCAL AI    /    {VERSION}", bg=navy, fg="#70decb").pack(pady=(0,10))
        self.tabs = []
        for j,i in enumerate([9,8,6,1,7,4,10,0,2,3,5]):
            name=pages[i][0]
            b = tk.Button(bar,text=f"  {j+1:02}     {name}",anchor="w",relief="flat",bd=0,
                          bg=navy,fg="white",pady=4,command=lambda i=i:self.page(i))
            b.pack(fill="x", padx=10,pady=2)
            self.tabs.append((i,b))
        tk.Label(bar,text="127.0.0.1   /   LOCAL",bg=navy,fg="#adc0cd").pack(side="bottom",pady=12)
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
        self.init_home()
        self.start_policy()
        self.init_migration()
        self.init_tuner()
        self.page(9)

    def close(self):
        if self.busy:
            messagebox.showinfo("任务执行中","请等待任务结束后再退出。")
        else:
            if self.tray:
                self.tray.stop()
            self.sensor.shutdown(wait=True)
            self.history.db.close()
            self.after_cancel(self.tick_job)
            self.cancel_auto_scan()
            self.pool.shutdown(wait=True)
            self.destroy()

    def show(self, text, state="已完成"):
        if self.current==10:
            self.tuner_status.set(f"{state} · {text[:140]}" if state.startswith("正在") else text[:160])
            return
        if self.current==2:
            self.lib_progress=""
            self.lib_status.set(state)
            self.lib_detail.set(text)
            return
        if self.current==5:
            return self.migration_message(text,state)
        if self.current==4:
            self.lab_note.set("正在测试，请稍候…" if state.startswith("正在") else text[:150])
            return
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
        self.clock.since.clear()
        self.busy = True
        self.show("大文件校验和首次模型加载可能需要几分钟。","正在运行…")
        self.audit_progress=""
        task = self.pool.submit(fn)
        def poll():
            if self.current==5:
                self.poll_migration()
            if self.current==10:
                self.poll_tuner()
            if not task.done():
                if self.current==2 and self.lib_progress:
                    self.lib_status.set(self.lib_progress)
                if self.current==3 and self.audit_progress:
                    self.status.config(text=self.audit_progress)
                self.after(100,poll)
                return
            self.busy = False
            if self.current==4:
                self.lab_model.config(state="readonly")
            try:
                (done or self.show)(task.result())
            except Exception as e:
                self.show(str(e) or type(e).__name__, "未完成 · 请检查提示")
        poll()

    def page(self, i):
        if self.busy:
            return
        self.cancel_auto_scan()
        for j,b in self.tabs:
            b.config(bg=teal if i==j else navy)
        self.current=i
        for child in self.panel.winfo_children():
            child.destroy()
        self.panel.pack_forget()
        self.legacy.pack_forget()
        if i>=6 or i in (1,2,4,5):
            self.panel.pack(fill="both",expand=True)
            if i==10:
                return self.tuner_page()
            if i==2:
                return self.library_page()
            if i==5:
                return self.migration_page()
            if i==9:
                return self.overview()
            if i==4:
                return self.lab_page()
            if i==1:
                return self.policy_page()
            if i==8:
                return self.runtime_page()
            return self.monitor_page() if i==6 else self.benchmarks()
        self.legacy.pack(fill="both",expand=True)
        for widget in self.box.winfo_children():
            widget.destroy()
        self.titlebar.config(text=pages[i][0])
        self.desc.config(text=pages[i][1])
        if i in (0,3):
            return self.health_panel(i==3)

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
