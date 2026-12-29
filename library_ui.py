import json
from pathlib import Path
from threading import Event
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from dashboard import action, ink, muted, teal, white
from hub import table
from engines import OLLAMA, STUDIO, LLAMA
import library as lib


class LibraryUI:
    def cancel_auto_scan(self):
        if getattr(self,"lib_timer",None):
            self.after_cancel(self.lib_timer)
            self.lib_timer=None

    def library_page(self):
        self.titlebar.config(text="模型文件")
        self.desc.config(text="进入时自动扫描。深度查重会读取同大小文件。隔离可恢复，永久清理后才释放空间。")
        db=self.history.db
        db.executescript("""
            CREATE TABLE IF NOT EXISTS folders(path TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS holds(id TEXT PRIMARY KEY, data TEXT);
        """)
        self.catalog=lib.Catalog()
        self.scan_stop=Event()
        self.lib_status=tk.StringVar(value="准备扫描")
        self.lib_detail=tk.StringVar()
        self.lib_filter=tk.StringVar(value="全部文件")
        self.lib_search=tk.StringVar()
        self.lib_target=tk.StringVar(value=STUDIO)
        self.lib_method=tk.StringVar(value="校验复制")
        self.lib_rows={}
        self.lib_progress=""
        head=tk.Frame(self.panel,bg=white,padx=8,pady=9)
        head.pack(fill="x")
        action(head,"重新扫描",self.scan_library)
        action(head,"深度查重",lambda:self.scan_library(True))
        for label,fn in [("停止扫描",self.scan_stop.set),("目录管理",self.manage_folders),("导出清单",self.export_library)]:
            ttk.Button(head,text=label,command=fn).pack(side="left",padx=3)
        tk.Label(self.panel,textvariable=self.lib_status,anchor="w",fg=teal,bg="#f2f6f8").pack(fill="x",pady=8)
        bar=tk.Frame(self.panel,bg=white,padx=9,pady=8)
        bar.pack(fill="x")
        self.lib_modes=ttk.Combobox(bar,textvariable=self.lib_filter,state="readonly",width=15,
                     values=("全部文件","同大小候选","内容重复","已硬链接","受保护","隔离区"))
        self.lib_modes.pack(side="left")
        self.lib_modes.bind("<<ComboboxSelected>>",lambda _:self.render_library())
        tk.Label(bar,text="搜索",bg=white,fg=muted).pack(side="left",padx=8)
        ttk.Entry(bar,textvariable=self.lib_search).pack(side="left",expand=True,fill="x")
        self.lib_search.trace_add("write",lambda *_:self.render_library())
        ttk.Button(bar,text="隔离区",command=lambda:self.switch_list("隔离区")).pack(side="left",padx=(8,0))
        self.lib_buttons=tk.Frame(self.panel,bg=white,pady=9,padx=5)
        self.lib_buttons.pack(side="bottom",fill="x")
        tk.Label(self.panel,textvariable=self.lib_detail,fg=ink,bg=white,anchor="w",justify="left",
                 wraplength=630,padx=12,pady=6,height=3).pack(side="bottom",fill="x")
        self.lib_table=table(self.panel,{"文件名":213,"平台":112,"大小":96,"状态":145,"摘要":95,"位置":320})
        self.lib_table.bind("<<TreeviewSelect>>",lambda _:self.library_selection())
        self.render_library()
        tree=self.lib_table
        def auto():
            self.lib_timer=None
            if self.current==2 and tree is self.lib_table and not self.busy and not self.lib_started:
                self.scan_library()
        self.lib_started=False
        self.lib_timer=self.after(300,auto)

    def library_roots(self):
        roots=lib.defaults()
        for i,(path,) in enumerate(self.history.db.execute("SELECT path FROM folders ORDER BY path")):
            roots[f"自定义 {i+1}"]=Path(path)
        return roots

    def manage_folders(self):
        if self.busy:
            return
        self.cancel_auto_scan()
        dialog=tk.Toplevel(self)
        dialog.title("扫描目录  ·  移除只取消扫描")
        dialog.transient(self)
        dialog.grab_set()
        tree=table(dialog,{"来源":142,"路径":480})
        def refresh():
            tree.delete(*tree.get_children())
            for name,path in self.library_roots().items():
                tree.insert("","end",values=(name,str(path)))
        def change(add):
            if add:
                path=filedialog.askdirectory(parent=dialog,mustexist=True)
                if not path:
                    return
                with self.history.db as db:
                    db.execute("INSERT OR IGNORE INTO folders VALUES(?)",(str(Path(path)),))
            elif tree.selection():
                name,path=tree.item(tree.selection()[0],"values")
                if name.startswith("自定义"):
                    with self.history.db as db:
                        db.execute("DELETE FROM folders WHERE path=?",(path,))
            refresh()
        def finish():
            dialog.destroy()
            self.scan_library()
        refresh()
        bar=ttk.Frame(dialog,padding=10)
        bar.pack(fill="x")
        action(bar,"添加目录",lambda:change(True))
        action(bar,"移除自定义目录",lambda:change(False))
        action(bar,"完成并扫描",finish)
        dialog.protocol("WM_DELETE_WINDOW",finish)

    def scan_library(self,deep=False,note=""):
        if self.busy:
            return
        self.cancel_auto_scan()
        self.lib_started=True
        roots=self.library_roots()
        self.scan_stop.clear()
        self.lib_progress=""
        def done(result):
            self.catalog=result
            if deep:
                self.switch_list("内容重复" if result.groups else "全部文件")
            else:
                self.switch_list("全部文件")
            if note:
                self.lib_detail.set(note)
        self.run(lambda:lib.scan(roots,deep,self.library_progress,self.scan_stop.is_set),done)

    def library_progress(self,text):
        self.lib_progress=text

    def switch_list(self,mode):
        self.lib_filter.set(mode)
        self.lib_search.set("")

    def render_library(self):
        view=self.lib_filter.get()
        query=self.lib_search.get().casefold()
        table_widget=self.lib_table
        table_widget.delete(*table_widget.get_children())
        self.lib_rows={}
        def add(row,values):
            if query in " ".join(values).casefold():
                key=table_widget.insert("","end",values=values)
                self.lib_rows[key]=row
        trash=view=="隔离区"
        if trash:
            for (data,) in self.history.db.execute("SELECT data FROM holds ORDER BY rowid DESC"):
                record=json.loads(data)
                path=Path(record["source"])
                add(record,(path.name,"隔离区",lib.size(record["length"]),"待处理",record["digest"][:10],str(path)))
        else:
            for r in self.catalog.items:
                duplicate=r.digest in self.catalog.groups
                candidate=r.length in self.catalog.candidates
                if view=="内容重复" and not duplicate or view=="同大小候选" and not candidate:
                    continue
                if view=="受保护" and not r.protected or view=="已硬链接" and r.links<2:
                    continue
                state="内容重复" if duplicate else ("候选" if candidate and not r.digest else "已扫描")
                if r.links>1:
                    state+=f" · {r.links} 链接"
                if r.protected:
                    state+=" · 保护"
                add(r,(r.path.name,r.platform,lib.size(r.length),state,r.digest[:10] or "—",str(r.path.parent)))
        bar=self.lib_buttons
        for child in bar.winfo_children():
            child.destroy()
        if trash:
            action(bar,"恢复原位",lambda:self.clean_file("restore"))
            ttk.Button(bar,text="永久清理…",style="Danger.TButton",command=lambda:self.clean_file("purge")).pack(side="left",padx=6)
            ttk.Button(bar,text="返回文件",command=lambda:self.switch_list("全部文件")).pack(side="left")
        else:
            for variable,values in [(self.lib_target,(STUDIO,LLAMA,OLLAMA)),(self.lib_method,("校验复制","同盘硬链接"))]:
                ttk.Combobox(bar,textvariable=variable,values=values,state="readonly",width=12).pack(side="left",padx=4)
            action(bar,"共享到…",self.share_file)
            ttk.Button(bar,text="隔离副本…",command=lambda:self.clean_file("hold")).pack(side="left",padx=6)
        c=self.catalog
        if not self.busy:
            self.lib_status.set(f"显示 {len(self.lib_rows)} 项    物理文件合计 {lib.size(c.total)}    重复 {len(c.groups)} 组    可清理上限 {lib.size(c.savings)}    提示 {len(c.warnings)}")
        self.lib_detail.set("隔离不释放空间。请先确认保留文件可用，再永久清理。" if trash else
                            "选择文件查看路径。深度查重后可隔离独立副本。扫描提示可在导出清单中查看。")

    def selected_file(self):
        ids=self.lib_table.selection()
        return self.lib_rows.get(ids[0]) if ids else None

    def library_selection(self):
        row=self.selected_file()
        if isinstance(row,dict):
            self.lib_detail.set(f"原位   {row['source']}\n保留   {row['keeper']}")
        elif row:
            keeper=self.catalog.keeper(row)
            detail="保留   "+str(keeper.path) if keeper else "受保护、分片、已共享或没有已核验的独立副本，不能隔离。"
            self.lib_detail.set(str(row.path)+"\n"+detail)

    def share_file(self):
        if self.busy:
            return
        item=self.selected_file()
        if not item:
            self.lib_detail.set("请先选择单文件 GGUF 模型。")
            return
        backend=self.lib_target.get()
        hard=self.lib_method.get()=="同盘硬链接"
        folder=filedialog.askdirectory(title=f"选择 {backend} 模型目录（Ollama 请选择导入暂存目录）",mustexist=True)
        if not folder:
            return
        warning="硬链接共用数据，修改任一路径会影响另一份。仅限只读使用。" if hard else f"将新增约 {lib.size(item.length)}。"
        if not messagebox.askyesno("确认共享",f"{item.path}\n→ {backend}   {folder}\n{warning}\n请确认许可允许使用。",default="no"):
            return
        def done(dest):
            with self.history.db as db:
                db.execute("INSERT OR IGNORE INTO folders VALUES(?)",(str(Path(folder)),))
            note=f"共享完成   {dest}"
            if backend==OLLAMA:
                note+=f"\n在该目录运行 ollama create {dest.stem} -f Modelfile，导入可能另占空间。"
            messagebox.showinfo("已校验共享文件",note)
            self.scan_library(note=note)
        self.run(lambda:lib.share(item,folder,backend,hard,self.library_progress),done)

    def clean_file(self,op):
        if self.busy:
            return
        row=self.selected_file()
        if not row:
            self.lib_detail.set("请先选择一行。")
            return
        try:
            rec=lib.plan(row,self.catalog.keeper(row)) if op=="hold" else row
            prompt={"hold":"将从原目录隐藏该文件。请先停用相关模型，确认没有工作流依赖这个路径。可恢复。",
                    "restore":"恢复到原路径，遇到同名文件会停止。",
                    "purge":"将永久删除隔离文件，不经过回收站。请确认保留副本可用，此操作不可撤销。"}[op]
            if not messagebox.askyesno("确认文件操作",f"{prompt}\n\n原位   {rec['source']}\n保留   {rec['keeper']}\n大小   {lib.size(rec['length'])}",default="no"):
                return
            if op=="hold":
                with self.history.db as db:
                    db.execute("INSERT INTO holds VALUES(?,?)",(rec["id"],json.dumps(rec)))
        except Exception as exc:
            self.lib_detail.set(str(exc))
            return
        def work():
            try:
                lib.operate(rec,op,self.library_progress)
            except Exception as exc:
                return str(exc)
        def done(error):
            if (error and op=="hold" and not lib.location(rec).exists()) or (not error and op!="hold"):
                with self.history.db as db:
                    db.execute("DELETE FROM holds WHERE id=?",(rec["id"],))
            if error:
                self.show(error,"操作已停止")
                return
            note={"hold":"已隔离，可在隔离区恢复。","restore":"已恢复原文件。","purge":"已永久清理隔离文件。"}[op]
            self.scan_library(note=note)
        self.run(work,done)

    def export_library(self):
        if self.busy:
            return
        dest=filedialog.asksaveasfilename(defaultextension=".json",filetypes=[("JSON","*.json")])
        if dest:
            from dataclasses import asdict
            data={"files":[asdict(r) for r in self.catalog.items],"warnings":self.catalog.warnings,
                  "missing":self.catalog.missing,"total":self.catalog.total,"potential":self.catalog.savings}
            try:
                with Path(dest).open("x",encoding="utf8") as out:
                    json.dump(data,out,default=str,ensure_ascii=False,indent=2)
                self.lib_detail.set("已保存清单   "+dest)
            except OSError as exc:
                self.lib_detail.set(str(exc))
