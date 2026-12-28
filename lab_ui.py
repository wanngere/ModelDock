import json
from pathlib import Path
import queue
from threading import Event
import tkinter as tk
from tkinter import ttk, filedialog

from agent_lab import score
from dashboard import action, stamp, ink, muted, teal, white
from engines import discover
from mcp_probe import LocalMCP
from workbench import text, PAPER
from hub import table


class Lab:
    def lab_page(self):
        self.titlebar.config(text="Agent 测试")
        self.desc.config(text="模型使用模拟库存工具，MCP 服务单独检查。两项都不会执行外部工具。")
        self.lab_note=tk.StringVar(value="刷新后选择已加载的对话模型，或切换到 MCP 服务。")
        self.lab_cancel=Event()
        self.lab_progress=queue.SimpleQueue()
        self.choices=[]
        self.lab_tabs=ttk.Notebook(self.panel)
        self.lab_tabs.pack(fill="both",expand=True)
        a,m,h=[tk.Frame(self.lab_tabs,bg=white,padx=12,pady=10) for _ in range(3)]
        for frame,name in [(a,"模型评分"),(m,"MCP 服务"),(h,"历史报告")]:
            self.lab_tabs.add(frame,text=name)
        head=tk.Frame(a,bg=white)
        head.pack(fill="x")
        self.lab_model=ttk.Combobox(head,state="readonly",width=32)
        self.lab_model.pack(side="left",fill="x",expand=True)
        action(head,"刷新模型",self.lab_scan)
        action(head,"开始评分",self.lab_start)
        ttk.Button(head,text="停止",command=self.stop_lab).pack(side="right")
        self.grade=text(a,"—  /  100",teal,18,True)
        self.grade.pack(anchor="w",pady=(10,0))
        text(a,"每项 20 分。失败和跳过均不得分，服务中断不计分。",muted,9).pack(anchor="w",pady=(0,8))
        self.checks=self.check_table(a)
        self.lab_model.bind("<<ComboboxSelected>>",lambda _:self.clear_grade())
        head=tk.Frame(m,bg=white)
        head.pack(fill="x")
        text(head,"http://127.0.0.1").pack(side="left")
        text(head,":").pack(side="left")
        self.mcp_port=tk.StringVar(value="8000")
        self.mcp_path=tk.StringVar(value="/mcp")
        for var,width in [(self.mcp_port,7),(self.mcp_path,16)]:
            ttk.Entry(head,textvariable=var,width=width).pack(side="left",padx=3)
        action(head,"检查连接",self.probe)
        text(m,"Streamable HTTP   /   握手、工具发现与参数结构检查。仅支持无需鉴权的本机服务。",
             muted,9,wraplength=620,justify="left").pack(anchor="w",pady=12)
        self.mcp_checks=self.check_table(m)
        text(h,"最近 100 次模型评分  ·  点选记录查看明细",muted,9).pack(anchor="w",pady=(0,6))
        self.previous=table(h,{"时间":155,"后端":115,"模型":210,"得分":76,"秒":70})
        self.past_checks=self.check_table(h)
        self.previous.bind("<<TreeviewSelect>>",self.past)
        self.load_reports()
        bar=tk.Frame(self.panel,bg=PAPER)
        bar.pack(fill="x",pady=(8,0))
        ttk.Button(bar,text="导出 JSON",command=self.export_lab).pack(side="right")
        tk.Label(bar,textvariable=self.lab_note,bg=PAPER,fg=ink,anchor="w",justify="left",
                 wraplength=560).pack(side="left",fill="x",expand=True)
        self.active_report=None
        self.probe_data=None
        if self.inventory[0]:
            self.fill_choices(self.inventory)
        elif self.home_status:
            self.fill_choices(self.home_status)

    def check_table(self,parent):
        t=table(parent,{"检查项":122,"结果":75,"说明":410})
        for state,color in [("通过",teal),("异常","#a85414"),("失败","#ad3838"),("跳过",muted)]:
            t.tag_configure(state,foreground=color)
        return t

    def fill_checks(self,target,items):
        target.delete(*target.get_children())
        for entry in items:
            target.insert("","end",values=entry,tags=(entry[1],))

    def clear_grade(self):
        self.active_report=None
        self.grade.config(text="—  /  100")
        self.fill_checks(self.checks,[])

    def lab_scan(self):
        ports={k:v.get().strip() for k,v in self.ports.items()}
        self.run(lambda:discover(ports),self.fill_choices)

    def fill_choices(self,inventory):
        self.clear_grade()
        self.choices=[m for m in inventory[0] if m.kind=="llm" and m.state in ("loaded","single")]
        self.lab_model.set("")
        self.lab_model["values"]=[f"{m.backend}   /   {m.target}" for m in self.choices]
        if self.choices:
            self.lab_model.current(0)
            self.lab_note.set(f"已发现 {len(self.choices)} 个对话实例。请确认选择。")
        else:
            self.lab_note.set("没有已载入的对话模型。请先在模型中心加载，再刷新。")

    def stop_lab(self):
        if self.busy:
            self.lab_cancel.set()
            self.lab_note.set("当前请求返回后停止评分，本次不保存。")

    def lab_start(self):
        index=self.lab_model.current()
        if self.busy:
            return
        if index<0:
            self.lab_note.set("请先刷新并选择模型。")
            return
        row=self.choices[index]
        if self.ports[row.backend].get().strip()!=str(row.port):
            self.lab_note.set("端口已修改，请刷新。")
            return
        self.lab_cancel.clear()
        self.clear_grade()
        self.lab_progress=queue.SimpleQueue()
        self.lab_model.config(state="disabled")
        stop,progress=self.lab_cancel.is_set,self.lab_progress.put
        self.run(lambda:score(row,stop,progress),self.graded)

    def graded(self,result):
        with self.history.db as db:
            db.execute("INSERT INTO agent_reports(report) VALUES(?)",(json.dumps(result),))
            db.execute("DELETE FROM agent_reports WHERE id NOT IN (SELECT id FROM agent_reports ORDER BY id DESC LIMIT 100)")
        self.load_reports()
        self.active_report=result
        self.grade.config(text=f"{result['score']}  /  100     ·     {result['seconds']:.1f} s")
        self.fill_checks(self.checks,result["checks"])
        self.lab_note.set("报告已存入本机。评分只代表此模型和后端在固定用例中的表现。")

    def load_reports(self):
        self.previous.delete(*self.previous.get_children())
        self.fill_checks(self.past_checks,[])
        self.old={}
        for ident,data in self.history.db.execute("SELECT id,report FROM agent_reports ORDER BY id DESC LIMIT 100"):
            item=json.loads(data)
            self.old[str(ident)]=item
            self.previous.insert("","end",iid=str(ident),values=(stamp(item["time"]),item["backend"],
                item["model"],item["score"],item["seconds"]))

    def past(self,event=None):
        ids=self.previous.selection()
        if ids:
            self.fill_checks(self.past_checks,self.old[ids[0]]["checks"])

    def probe(self):
        if self.busy:
            return
        port,path=self.mcp_port.get(),self.mcp_path.get()
        self.fill_checks(self.mcp_checks,[])
        self.probe_data=None
        def done(results):
            self.fill_checks(self.mcp_checks,results)
            self.probe_data=dict(port=port,path=path,checks=results)
            self.lab_note.set("服务检查结束。未向模型发送外部工具信息。")
        self.run(lambda:LocalMCP(port,path).inspect(),done)

    def export_lab(self):
        ids=self.previous.selection()
        report=[self.active_report,self.probe_data,self.old.get(ids[0]) if ids else None][self.lab_tabs.index("current")]
        if not report:
            self.lab_note.set("当前没有可导出的报告，请完成测试或在历史中点选记录。")
            return
        path=filedialog.asksaveasfilename(defaultextension=".json",initialfile="ModelDock-report.json")
        if path:
            try:
                Path(path).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
                self.lab_note.set("报告已导出。")
            except OSError as exc:
                self.lab_note.set(str(exc))
