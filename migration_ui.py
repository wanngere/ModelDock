from dataclasses import asdict
import json
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter.scrolledtext import ScrolledText

import core
import portable as p
from engines import OLLAMA, STUDIO, LLAMA
from scheduler import Policy
from dashboard import teal, ink


def report_text(data):
    return "\n".join(f"{k}    {v}" for k,v in data.items())


class Migration:
    def init_migration(self):
        db=self.history.db
        db.execute("CREATE TABLE IF NOT EXISTS migration(id INTEGER PRIMARY KEY, ports TEXT)")
        row=db.execute("SELECT ports FROM migration WHERE id=1").fetchone()
        if row:
            for name,value in json.loads(row[0]).items():
                self.ports[name].set(str(value))
        self.bundle_exe=Path(sys.executable).resolve() if getattr(sys,"frozen",False) else None
        packaged=self.bundle_exe and (self.bundle_exe.parent/p.INDEX).is_file()
        self.bundle=tk.StringVar(value=str(self.bundle_exe.parent) if packaged else "")
        self.destination=tk.StringVar()
        self.migrate_mode=tk.StringVar(value="原样恢复")
        self.src_paths={name:(tk.BooleanVar(),tk.StringVar(value=str(path))) for name,path in
                        [(OLLAMA,core.STORE),(STUDIO,core.ROOTS[STUDIO]),(LLAMA,"")]}
        self.attachments={"配置文件":(),"依赖附件":()}
        self.copy_status=None

    def migration_page(self):
        self.titlebar.config(text="迁移复现")
        self.desc.config(text="打包模型与工作台设置，在独立目录安装。切换版本前请退出使用该目录的服务。")
        tabs=ttk.Notebook(self.panel)
        tabs.pack(fill="x")
        build,install,legacy=[tk.Frame(tabs,bg="white",padx=14,pady=10) for _ in range(3)]
        for frame,title in zip((build,install,legacy),("  制作离线包  ","  安装与回滚  ","  旧版 Ollama  ")):
            tabs.add(frame,text=title)
        def row(frame):
            line=tk.Frame(frame,bg="white")
            line.pack(fill="x",pady=3)
            return line
        def button(parent,title,fn):
            b=ttk.Button(parent,text=title,command=lambda:None if self.busy else fn())
            b.pack(side="left",padx=(0,6))
            return b
        def directory(frame,title,var,enabled=None):
            line=row(frame)
            def select():
                path=filedialog.askdirectory(title=title,mustexist=True)
                if path:
                    var.set(path)
                    if enabled is not None:
                        enabled.set(True)
                    if var is self.destination:
                        self.reload_versions()
            if enabled is None:
                tk.Label(line,text=title,width=12,anchor="w",bg="white").pack(side="left")
            else:
                tk.Checkbutton(line,text=title,width=11,anchor="w",variable=enabled,bg="white").pack(side="left")
            ttk.Entry(line,textvariable=var).pack(side="left",fill="x",expand=True,padx=6)
            button(line,"浏览",select)
        for backend,(enabled,path) in self.src_paths.items():
            directory(build,backend,path,enabled)
        line=row(build)
        def attachment(key):
            def choose():
                files=filedialog.askopenfilenames(title=key+" · 取消可清空本项")
                self.attachments[key]=files
                b.config(text=f"{key}  {len(files)}")
            b=button(line,f"{key}  {len(self.attachments[key])}",choose)
        for key in self.attachments:
            attachment(key)
        button(line,"检测依赖",lambda:self.plan("check"))
        button(line,"生成离线包…",lambda:self.plan("build"))
        tk.Label(build,text="自动包含端口与调度规则。配置请先脱敏，第三方安装包需自行添加。",bg="white",fg=teal).pack(anchor="w",pady=6)
        directory(install,"离线包目录",self.bundle)
        directory(install,"目标父目录",self.destination)
        line=row(install)
        ttk.Combobox(line,textvariable=self.migrate_mode,width=19,state="readonly",
                     values=("原样恢复",OLLAMA,STUDIO,LLAMA)).pack(side="left",padx=(0,8))
        button(line,"预览并安装",lambda:self.plan("install"))
        tk.Label(line,text="跨后端仅迁移单文件 GGUF",bg="white",fg=teal).pack(side="left")
        line=row(install)
        self.version_box=ttk.Combobox(line,state="readonly",width=28)
        self.version_box.pack(side="left",padx=(0,8))
        button(line,"刷新版本",self.reload_versions)
        button(line,"回滚到此版本",lambda:self.plan("rollback"))
        line=row(legacy)
        button(line,"备份模型库",lambda:self.move(False))
        button(line,"从备份恢复",lambda:self.move(True))
        tk.Label(legacy,text=str(core.STORE),bg="white",fg=ink).pack(anchor="w")
        self.migration_status=tk.Label(self.panel,bg="#f2f6f8",fg=teal,anchor="w")
        self.migration_status.pack(fill="x",pady=(12,4))
        self.copy_bar=ttk.Progressbar(self.panel,maximum=100)
        self.copy_bar.pack(fill="x")
        self.migration_log=ScrolledText(self.panel,wrap="char",height=4,relief="flat",fg=ink,padx=12,pady=10,spacing3=4)
        self.migration_log.pack(fill="both",expand=True,pady=7)
        self.show("勾选要迁移的模型目录，也可以只导出配置。请暂停下载并检查模型许可。\n"
                  "配置支持 JSON、YAML、INI、TOML 和 Modelfile。依赖附件支持 EXE、MSI、ZIP、WHL 等。\n"
                  "仅安装可信来源的包。旧版 ModelDock-backup 请使用「旧版 Ollama」。","就绪")
        if self.bundle.get():
            tabs.select(install)
        self.reload_versions()

    def migration_message(self,text,state):
        self.copy_status=None
        self.migration_status.config(text=state)
        self.copy_bar["value"]=0
        self.migration_log.config(state="normal")
        self.migration_log.delete("1.0","end")
        self.migration_log.insert("end",text)
        self.migration_log.config(state="disabled")

    def progress_copy(self,done,total,key):
        self.copy_status=(done,total,key)

    def poll_migration(self):
        if self.copy_status:
            done,total,key=self.copy_status
            self.copy_bar["value"]=done*100/max(total,1)
            self.migration_status.config(text=f"复制与校验    {p.readable(done)} / {p.readable(total)}    {key[-44:]}")

    def reload_versions(self):
        dest=self.destination.get().strip()
        try:
            versions=p.versions(dest) if dest else []
        except Exception as err:
            versions=[]
            self.show(str(err),"无法读取历史")
        self.version_box["values"]=versions
        self.version_box.set(versions[0] if versions else "")

    def plan(self,op):
        try:
            settings=p.check_settings({"ports":self.server_ports(),"policy":asdict(self.policy)})
            if op=="check":
                self.run(lambda:report_text(p.dependencies(settings["ports"])))
                return
            mode=self.migrate_mode.get()
            mode="native" if mode=="原样恢复" else mode
            source=self.bundle.get().strip()
            folders={name:path.get().strip() for name,(enabled,path) in self.src_paths.items() if enabled.get()}
            extras=list(self.attachments.values())
            if op=="build":
                if "" in folders.values():
                    raise ValueError("请填写所选模型的目录")
                dest=filedialog.askdirectory(title="选择离线包输出目录",mustexist=True)
                if not dest:
                    return
            else:
                dest=self.destination.get().strip()
                if not dest or not Path(dest).is_dir():
                    raise ValueError("请先选择已有的目标父目录")
                if op=="rollback":
                    version=self.version_box.get()
                    if version not in p.versions(dest):
                        raise ValueError("请刷新并选择历史版本")
                    if messagebox.askyesno("回滚环境",f"{p.workspace(dest)}\n恢复到 {version}，保留当前版本。\n确认已关闭相关服务？",default="no"):
                        self.disarm()
                        self.run(lambda:p.rollback(dest,version,settings),self.activated)
                    return
                if not source:
                    raise ValueError("请选择包含 ModelDock.json 的目录")
            def preview():
                report=p.dependencies(settings["ports"],dest)
                if op=="build":
                    items=p.sources(folders,*extras,self.bundle_exe)
                    meta=None
                else:
                    meta,items=p.load_index(source)
                    items=p.convert(items,mode)
                return report,items,meta
            def confirm(plan):
                report,items,meta=plan
                size=sum(i.size for i in items)
                msg=f"{len(items)} 个文件    {p.readable(size)}    可用 {report['可用空间']}\n"
                details=report_text(report)
                if op=="build":
                    msg+=f"输出到 {dest}\n请核对配置与附件，确认生成？"
                    task=lambda:p.make_package(dest,items,settings,report,self.progress_copy)
                    done=self.built
                else:
                    ports=meta["settings"]["ports"]
                    msg+=f"{self.migrate_mode.get()} → {p.workspace(dest) / 'current'}\n{ports}\n将替换工作台端口与规则，保留旧版本。"
                    if mode!="native":
                        msg+="\n仅导入单文件 GGUF，跳过其他权重和原生模板。"
                    msg+="\n确认来源可信且已关闭相关服务？"
                    details+="\n\n源端\n"+report_text(meta["dependencies"])
                    task=lambda:p.install(dest,source,mode,settings,meta,self.progress_copy)
                    done=self.activated
                self.show(msg+"\n"+details+"\n\n"+"\n".join(i.key for i in items[:200]),"迁移预览")
                if messagebox.askyesno("确认迁移",msg,default="no"):
                    if meta:
                        self.disarm()
                    self.run(task,done)
            self.run(preview,confirm)
        except Exception as exc:
            self.show(str(exc),"请检查设置")

    def built(self,path):
        self.bundle.set(str(path))
        self.show(f"{path}\n\n请复制整个文件夹，保留清单与所有子目录。","已生成并校验离线包")

    def activated(self,result):
        current,saved,settings=result
        try:
            with self.history.db as db:
                db.execute("INSERT OR REPLACE INTO policy VALUES(1,?)",(json.dumps(settings["policy"]),))
                db.execute("INSERT OR REPLACE INTO migration VALUES(1,?)",(json.dumps(settings["ports"]),))
        except Exception as exc:
            self.reload_versions()
            raise RuntimeError(f"目录已切换，配置保存失败。请回滚到 {saved.name}。{exc}") from exc
        self.policy=Policy(**settings["policy"])
        self.base.set(str(self.policy.base))
        self.delay.set(str(self.policy.minutes))
        self.pressure.set(self.policy.pressure_only)
        for name,value in settings["ports"].items():
            self.ports[name].set(str(value))
        self.inventory=([],["等待刷新"])
        self.home_status=None
        self.reload_versions()
        self.show(f"当前环境   {current}\n上个版本   {saved.name}\n端口与调度规则已恢复，自动释放已关闭。\n"
                  "按需将 OLLAMA_MODELS 指向 ollama，LM Studio 模型目录指向 lmstudio，llama-server 加载 llama 下的文件。\n"
                  "imports 下请进入各模型目录运行 ollama create 自定义英文名 -f Modelfile。\n"
                  "config 和 installers 需手动应用。启动后端后请重新检测依赖。","环境切换成功")
