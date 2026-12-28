import time
import tkinter as tk
from tkinter import ttk,messagebox
from threading import Event

import health as h
from dashboard import action
from engines import PORTS,OLLAMA,Client


class HealthUI:
    def raw_ports(self):
        return {name:v.get().strip() for name,v in self.ports.items()}

    def health_panel(self,offline):
        self.audit_progress=""
        self.audit_stop=Event()
        if not offline:
            self.fix_plan=None
            action(self.box,"开始诊断",self.diagnose_now)
            action(self.box,"一键修复",self.repair)
            action(self.box,"离线验收",lambda:self.page(3))
            self.show("检查三个本机后端、端口占用、模型驻留、磁盘、内存和显存。\n\n"
                      "未使用的后端可以忽略。修复前会列出具体变更，不删除文件、不修改防火墙。","等待诊断")
            return
        self.audit_choice=tk.StringVar()
        self.service=tk.StringVar(value=OLLAMA)
        self.audit_models={}
        line=tk.Frame(self.box,bg="white")
        line.pack(fill="x",pady=(0,10))
        select=ttk.Combobox(line,values=list(PORTS),textvariable=self.service,state="readonly",width=13)
        select.pack(side="left",padx=4)
        combo=ttk.Combobox(line,textvariable=self.audit_choice,state="readonly",width=26)
        combo.pack(side="left",fill="x",expand=True,padx=6)
        def clear(*_):
            self.audit_models={}
            self.audit_choice.set("")
            combo["values"]=()
        clear()
        select.bind("<<ComboboxSelected>>",clear)
        def refresh():
            if self.busy:
                return
            name=self.service.get()
            clear()
            def done(rows):
                if name!=self.service.get():
                    return self.show("后端已改变，请刷新。")
                self.audit_models={f"{i+1}  {r.target}":r for i,r in enumerate(rows)}
                combo["values"]=list(self.audit_models)
                if rows:
                    combo.current(0)
                self.show(f"可测对话模型 {len(rows)} 项。请断开外网并保留回环，再开始评分。\n"
                          "LM Studio 和 llama.cpp 请先在模型中心加载本地实例。")
            self.with_client(lambda client:self.run(lambda:h.candidates(client),done))
        action(line,"刷新模型",refresh)
        bar=tk.Frame(self.box,bg="white")
        bar.pack(fill="x")
        action(bar,"校验模型",lambda:self.audit(False))
        action(bar,"离线评分",lambda:self.audit(True))
        action(bar,"监测 30 秒",lambda:self.with_client(self.watch))
        ttk.Button(bar,text="结束监测",command=self.audit_stop.set).pack(side="left",padx=5)
        self.show("01    先加载本地对话模型，再断开 Wi-Fi、网线与 VPN，保留回环。\n"
                  "02    刷新并选择模型。离线评分会发送固定短提示，可能加载模型。\n"
                  "03    也可单独监测 30 秒，同时在其他客户端操作。报告含进程 ID 与远端 IP，分享前请脱敏。\n\n"
                  "Ollama 核对本地清单和数据层。其他后端核对已加载实例。仅测试可信的本地服务。","等待验收")

    def with_client(self,fn):
        if self.busy:
            return
        name=self.service.get()
        try:
            client=Client(name,self.ports[name].get())
        except ValueError:
            self.show("请在部署诊断中检查端口。","配置错误")
            return
        fn(client)

    def audit(self,infer):
        row=self.audit_models.get(self.audit_choice.get())
        if self.busy:
            return
        if not row or row.backend!=self.service.get():
            self.show("请刷新并选择本地模型。","等待选择")
            return
        if infer and not messagebox.askyesno("开始离线评分","请先断开外网，保留本机回环。\n将发送固定提示 Reply OK，可能加载模型。继续？",default="no"):
            return
        self.run(lambda:h.assess(row,self.notify_health) if infer else
                 h.verify_local(Client(row.backend,row.port),row))

    def notify_health(self,text):
        self.audit_progress=text

    def watch(self,client):
        self.audit_stop.clear()
        def task():
            started=time.monotonic()
            data=h.monitor(client.port,lambda:self.audit_stop.wait(30),self.notify_health)
            return f"{client.backend}   {client.port}    采样 {time.monotonic()-started:.1f} 秒\n\n"+data.report()
        self.run(task)

    def diagnose_now(self,preamble="",offer=False):
        if self.busy:
            return
        raw=self.raw_ports()
        self.fix_plan=None
        def done(result):
            self.fix_plan=(raw,result)
            changes=result.proposal()
            self.show(preamble+"\n".join(result.lines)+"\n\n"+
                      ("可修复项\n"+changes if changes else "暂无可自动修复项。"),"诊断完成")
            if offer and changes:
                self.repair()
        self.run(lambda:h.diagnose(raw),done)

    def repair(self):
        if self.busy:
            return
        if not self.fix_plan or self.fix_plan[0]!=self.raw_ports():
            self.diagnose_now(offer=True)
            return
        raw,result=self.fix_plan
        if not result.proposal():
            messagebox.showinfo("一键修复","当前没有可自动修复项，请参考诊断建议。")
            return
        if not messagebox.askyesno("确认修复",result.proposal()+
                "\n端口变更将保存，自动释放会停止。完成后重新诊断。继续？",default="no"):
            return
        self.disarm()
        self.fix_plan=None
        if result.ports:
            import json
            ports=h.port_numbers({**raw,**result.ports})
            if not ports:
                return self.diagnose_now("端口存在冲突，请手动修改。\n")
            try:
                with self.history.db as db:
                    db.execute("INSERT OR REPLACE INTO migration VALUES(1,?)",(json.dumps(ports),))
            except Exception as exc:
                return self.show(str(exc),"端口未保存")
            for name,port in ports.items():
                self.ports[name].set(str(port))
            self.inventory=([],["等待刷新"])
            self.home_status=None
        def apply():
            if result.launch:
                try:
                    h.start_ollama()
                except Exception as exc:
                    return "启动未确认。"+h.explain(exc)+"\n\n"
            return "已执行修复，以下为复检结果。\n\n"
        self.run(apply,self.diagnose_now)
