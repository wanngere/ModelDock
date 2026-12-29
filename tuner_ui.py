"""Tkinter UI mixin for ModelDock v0.9 Domain Tuner (能力优化).

Only the Tk main thread reads/writes self.tuner_store and Tk variables.
Background workers receive frozen copies and report progress via SimpleQueue.
"""
from copy import deepcopy
import json
from pathlib import Path
import queue
import random
from threading import Event
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
import uuid

from dashboard import action, font, ink, muted, stamp, teal, white
from engines import OLLAMA, discover
from hub import table
import tuner as t
from workbench import PAPER, text

_REASONING_HINTS = ("qwen3", "deepseek-r1", "qwq", "-r1", "r1:", "thinking")
_MODE_MAP = [("快速 A/B（开发集）", "quick_ab"), ("逐步消融 A/B/C/D", "ablation"), ("独立测试（保留集）", "independent_test")]
_FS_MODE_MAP = [("原生 MESSAGE", "native_messages"), ("折叠进 SYSTEM 末尾（高兼容）", "fold_to_system"), ("仅固化 SYSTEM 与参数", "system_only")]


class TunerUI:
    def init_tuner(self):
        self.tuner_store = t.TunerStore(self.history.db)
        self.tuner_store.init_schema()
        self.tuner_cancel = Event()
        self.tuner_progress = queue.SimpleQueue()
        self.tuner_obs_queue = queue.SimpleQueue()
        self.tuner_run_id = ""
        self.tuner_dirty = False
        self.tuner_choices = []
        self.tuner_profile = None
        self.tuner_cases = []
        self.tuner_active_run = None
        self.tuner_active_snap = None
        self.tuner_active_obs = []
        self.tuner_active_reviews = []
        self.tuner_blind_order = {}
        self.tuner_last_delivery = None
        self.tuner_last_bundle = None
        self.tuner_status = tk.StringVar(value="选择本机已加载模型与方案，或写下领域想法一键起草。")
        self.tuner_kpi = tk.StringVar(value="暂无评测记录 · 仅开发评测")
        self.tuner_blind = tk.BooleanVar(value=False)
        self.tuner_parallel = tk.BooleanVar(value=False)

    def poll_tuner(self):
        if self.current != 10:
            return
        last = None
        while True:
            try:
                last = self.tuner_progress.get_nowait()
            except queue.Empty:
                break
        if last:
            self.tuner_status.set(last)
        while True:
            try:
                obs = self.tuner_obs_queue.get_nowait()
            except queue.Empty:
                break
            if obs.get("run_id") == self.tuner_run_id:
                self.tuner_store.save_observation(obs)

    def tuner_page(self):
        self.titlebar.config(text="能力优化")
        self.desc.config(text="免训练领域适配、隔离评测与交付回归 · 严守本地 127.0.0.1，不改写原始模型权重。")

        # Top shared bar: base model + profile selector
        top = tk.Frame(self.panel, bg=white, padx=10, pady=8)
        top.pack(fill="x", pady=(0, 8))
        r1 = tk.Frame(top, bg=white)
        r1.pack(fill="x")
        text(r1, "基座模型", ink, 9, True).pack(side="left", padx=(0, 6))
        self.tuner_model = ttk.Combobox(r1, state="readonly", width=20)
        self.tuner_model.pack(side="left", padx=(0, 6), fill="x", expand=True)
        self.tuner_model.bind("<<ComboboxSelected>>", lambda _: self._tuner_on_model_change())
        action(r1, "刷新模型", self.tuner_scan_models)
        text(r1, "当前方案", ink, 9, True).pack(side="left", padx=(12, 6))
        self.tuner_prof_box = ttk.Combobox(r1, state="readonly", width=20)
        self.tuner_prof_box.pack(side="left", padx=(0, 6), fill="x", expand=True)
        self.tuner_prof_box.bind("<<ComboboxSelected>>", lambda _: self._tuner_pick_profile())
        for lbl, fn in [("新建", self.tuner_new_profile), ("保存", self.tuner_save_profile),
                        ("删除", self.tuner_delete_profile), ("导入", self.tuner_import_json), ("导出", self.tuner_export_json)]:
            style = {"保存":"Accent.TButton", "删除":"Danger.TButton"}.get(lbl, "TButton")
            ttk.Button(r1, text=lbl, command=fn, style=style).pack(side="left", padx=2)

        # 4-tab Notebook
        self.tuner_tabs = ttk.Notebook(self.panel)

        tab1, tab2, tab3, tab4 = [tk.Frame(self.tuner_tabs, bg=white, padx=10, pady=8) for _ in range(4)]
        for frame, name in [(tab1, " 1. 想法与方案 "), (tab2, " 2. 领域测试集 "),
                            (tab3, " 3. 对照评测与复核 "), (tab4, " 4. 固化交付与回归 ")]:
            self.tuner_tabs.add(frame, text=name)
        self.tuner_tabs.bind("<<NotebookTabChanged>>", lambda _: self._tuner_on_tab_change())

        self._build_tab_profile(tab1)
        self._build_tab_dataset(tab2)
        self._build_tab_eval(tab3)
        self._build_tab_deliver(tab4)

        # Bottom status bar
        bar = tk.Frame(self.panel, bg=PAPER)
        bar.pack(side="bottom",fill="x", pady=(6, 0))
        ttk.Button(bar, text="导出评测报告 JSON", command=self.tuner_export_report).pack(side="right")
        ttk.Button(bar, text="停止", style="Danger.TButton", command=self.tuner_stop).pack(side="right", padx=(0, 6))
        tk.Label(bar, textvariable=self.tuner_status, bg=PAPER, fg=ink, anchor="w", justify="left",
                 wraplength=600).pack(side="left", fill="x", expand=True)

        self.tuner_tabs.pack(fill="both", expand=True)
        self._tuner_refresh_profiles()
        if self.inventory[0]:
            self._tuner_fill_models(self.inventory)
        else:
            self._tuner_fill_models(self.home_status or self.inventory)

    # ------------------------------------------------------------------ Tab 1
    def _build_tab_profile(self, parent):
        head = tk.Frame(parent, bg=white)
        head.pack(fill="x", pady=(0, 6))
        text(head, "方案名称", ink, 9).pack(side="left")
        self.tuner_name = tk.StringVar()
        ttk.Entry(head, textvariable=self.tuner_name, width=20).pack(side="left", padx=(4, 10))
        text(head, "起点模板", ink, 9).pack(side="left")
        self.tuner_tpl = ttk.Combobox(head, state="readonly", width=18,
                                      values=[f"{k} | {v['label']}" for k, v in t.TEMPLATES.items()])
        self.tuner_tpl.current(0)
        self.tuner_tpl.pack(side="left", padx=(4, 6))
        ttk.Button(head, text="套用模板", command=self.tuner_apply_template).pack(side="left", padx=(0, 6))
        action(head, "用本机模型一键起草", self.tuner_draft)

        idea_row = tk.Frame(parent, bg=white)
        idea_row.pack(fill="x", pady=(0, 6))
        text(idea_row, "领域想法", ink, 9).pack(side="left")
        self.tuner_idea = tk.StringVar()
        ttk.Entry(idea_row, textvariable=self.tuner_idea).pack(side="left", fill="x", expand=True, padx=(6, 0))

        body = tk.Frame(parent, bg=white)
        body.pack(fill="both", expand=True)
        left = tk.Frame(body, bg=white)
        right = tk.Frame(body, bg=white, width=244)
        right.pack(side="right", fill="y")
        ttk.Separator(body, orient="vertical").pack(side="right",fill="y",padx=14)
        left.pack(side="left", fill="both", expand=True)
        right.pack_propagate(False)

        text(left, "系统指令  /  System Prompt", ink, 9, True).pack(anchor="w")
        self.tuner_sys = ScrolledText(left, padx=12, pady=10, spacing2=4, height=7, wrap="word", font=(font, 9))
        self.tuner_sys.pack(fill="both", expand=True, pady=(2, 6))
        self.tuner_sys.bind("<<Modified>>", self._tuner_mark_dirty)

        fs_bar = tk.Frame(left, bg=white)
        fs_bar.pack(fill="x")
        text(fs_bar, "少样本示例 (Few-shot，最多 8 组)", ink, 9, True).pack(side="left")
        ttk.Button(fs_bar, text="删除选中", style="Danger.TButton", command=self.tuner_del_fs).pack(side="right", padx=2)
        ttk.Button(fs_bar, text="+ 添加示例", command=self.tuner_add_fs).pack(side="right", padx=2)
        self.tuner_fs_tree = table(left, {"用户输入": 220, "期望回复": 240})

        # Right column: baked params vs eval-control params
        text(right, "模型固化参数", teal, 10, True).pack(anchor="w", pady=(0, 4))
        self.tuner_pvars = {}
        for key, label in [("temperature", "temperature"), ("top_p", "top_p"),
                           ("repeat_penalty", "repeat_penalty"), ("num_ctx", "num_ctx")]:
            row = tk.Frame(right, bg=white)
            row.pack(fill="x", pady=2)
            text(row, label, ink, 9).pack(side="left")
            v = tk.StringVar(value=str(t.DEFAULT_PARAMS[key]))
            v.trace_add("write", lambda *_: self._tuner_set_dirty())
            self.tuner_pvars[key] = v
            ttk.Entry(row, textvariable=v, width=10, justify="right").pack(side="right")

        text(right, "评测控制参数（不固化）", teal, 10, True).pack(anchor="w", pady=(10, 4))
        for key, label in [("max_tokens", "max_tokens"), ("seed", "seed (可空)")]:
            row = tk.Frame(right, bg=white)
            row.pack(fill="x", pady=2)
            text(row, label, ink, 9).pack(side="left")
            v = tk.StringVar(value=str(t.DEFAULT_PARAMS[key]))
            v.trace_add("write", lambda *_: self._tuner_set_dirty())
            self.tuner_pvars[key] = v
            ttk.Entry(row, textvariable=v, width=10, justify="right").pack(side="right")
        self.tuner_reason_hint = tk.Label(right, text="", bg=white, fg="#a85414", font=(font, 8), wraplength=215, justify="left")
        self.tuner_reason_hint.pack(anchor="w", pady=(8, 0))

    # ------------------------------------------------------------------ Tab 2
    def _build_tab_dataset(self, parent):
        top = tk.Frame(parent, bg=white)
        top.pack(fill="x", pady=(0, 6))
        self.tuner_ds_info = tk.StringVar(value="开发 0 题 · 保留 0 题 · 未冻结")
        tk.Label(top, textvariable=self.tuner_ds_info, bg=white, fg=teal, font=(font, 9, "bold")).pack(side="left")
        for lbl, fn in [("冻结题集", self.tuner_freeze_ds), ("查重检查", self.tuner_check_leak),
                        ("按组划分 80/20", self.tuner_auto_split), ("删除题", self.tuner_del_case), ("+ 新增题", self.tuner_add_case)]:
            style = {"冻结题集":"Accent.TButton", "删除题":"Danger.TButton"}.get(lbl, "TButton")
            ttk.Button(top, text=lbl, command=fn, style=style).pack(side="right", padx=2)

        pane = ttk.PanedWindow(parent, orient="horizontal")
        pane.pack(fill="both", expand=True)
        left = tk.Frame(pane, bg=white)
        right = tk.Frame(pane, bg=white, padx=6)
        pane.add(left, weight=2)
        pane.add(right, weight=3)

        self.tuner_case_tree = table(left, {"划分": 48, "组号": 78, "标题": 140, "模式": 65, "关键": 40})
        self.tuner_case_tree.bind("<<TreeviewSelect>>", lambda _: self._tuner_load_case_editor())

        # Compact case editor
        self.tc_vars = {
            "title": tk.StringVar(), "split": tk.StringVar(value="dev"), "group_id": tk.StringVar(),
            "mode": tk.StringVar(value="rules_only"), "must_include": tk.StringVar(),
            "must_exclude": tk.StringVar(), "regex": tk.StringVar(), "json_valid": tk.BooleanVar(),
            "json_keys": tk.StringVar(), "max_chars": tk.StringVar(), "required_checks": tk.StringVar(),
            "expected": tk.StringVar(), "abs_tolerance": tk.StringVar(), "critical_fields": tk.StringVar(),
            "allow_extra": tk.BooleanVar(value=True), "rubric": tk.StringVar(), "critical": tk.BooleanVar(),
        }
        r1 = tk.Frame(right, bg=white)
        r1.pack(fill="x", pady=2)
        for lbl, key, w in [("标题", "title", 14), ("组号", "group_id", 10)]:
            text(r1, lbl, ink, 9).pack(side="left")
            ttk.Entry(r1, textvariable=self.tc_vars[key], width=w).pack(side="left", padx=(3, 6))
        ttk.Combobox(r1, textvariable=self.tc_vars["split"], state="readonly", width=5, values=["dev", "test"]).pack(side="left", padx=2)
        ttk.Combobox(r1, textvariable=self.tc_vars["mode"], state="readonly", width=10,
                     values=["rules_only", "exact", "fields", "rubric"]).pack(side="left", padx=2)
        tk.Checkbutton(r1, text="关键题", variable=self.tc_vars["critical"], bg=white).pack(side="left", padx=4)

        text(right, "题干 Prompt", ink, 9).pack(anchor="w")
        self.tc_prompt = ScrolledText(right, height=4, wrap="word", font=(font, 9))
        self.tc_prompt.pack(fill="x", pady=(2, 4))

        for lbl, key in [("必含词(逗号分隔)", "must_include"), ("禁含词(逗号分隔)", "must_exclude")]:
            row = tk.Frame(right, bg=white)
            row.pack(fill="x", pady=1)
            text(row, lbl, ink, 9).pack(side="left")
            ttk.Entry(row, textvariable=self.tc_vars[key]).pack(side="left", fill="x", expand=True, padx=(4, 0))
        r_reg = tk.Frame(right, bg=white)
        r_reg.pack(fill="x", pady=1)
        text(r_reg, "正则表达式 (regex)", ink, 9).pack(side="left")
        self.tc_regex_entry = ttk.Entry(r_reg, textvariable=self.tc_vars["regex"])
        self.tc_regex_entry.pack(side="left", fill="x", expand=True, padx=(4, 0))

        r2 = tk.Frame(right, bg=white)
        r2.pack(fill="x", pady=2)
        tk.Checkbutton(r2, text="JSON合法", variable=self.tc_vars["json_valid"], bg=white).pack(side="left")
        text(r2, "键", ink, 9).pack(side="left", padx=(4, 2))
        ttk.Entry(r2, textvariable=self.tc_vars["json_keys"], width=14).pack(side="left", padx=(0, 6))
        text(r2, "最大字数", ink, 9).pack(side="left")
        ttk.Entry(r2, textvariable=self.tc_vars["max_chars"], width=6).pack(side="left", padx=(3, 6))
        text(r2, "必须项ID", ink, 9).pack(side="left")
        ttk.Entry(r2, textvariable=self.tc_vars["required_checks"], width=16).pack(side="left", padx=3)

        r3 = tk.Frame(right, bg=white)
        r3.pack(fill="x", pady=2)
        text(r3, "参考答案(exact文本或fields JSON)", ink, 9).pack(side="left")
        ttk.Entry(r3, textvariable=self.tc_vars["expected"]).pack(side="left", fill="x", expand=True, padx=(4, 0))

        r4 = tk.Frame(right, bg=white)
        r4.pack(fill="x", pady=2)
        text(r4, "容差JSON", ink, 9).pack(side="left")
        ttk.Entry(r4, textvariable=self.tc_vars["abs_tolerance"], width=14).pack(side="left", padx=(3, 6))
        text(r4, "关键字段", ink, 9).pack(side="left")
        ttk.Entry(r4, textvariable=self.tc_vars["critical_fields"], width=12).pack(side="left", padx=(3, 6))
        tk.Checkbutton(r4, text="允许额外键", variable=self.tc_vars["allow_extra"], bg=white).pack(side="left")

        r5 = tk.Frame(right, bg=white)
        r5.pack(fill="x", pady=2)
        text(r5, "开放评分要点 Rubric", ink, 9).pack(side="left")
        ttk.Entry(r5, textvariable=self.tc_vars["rubric"]).pack(side="left", fill="x", expand=True, padx=(4, 6))
        ttk.Button(r5, text="更新本题", command=self.tuner_save_case_edit).pack(side="right")

    # ------------------------------------------------------------------ Tab 3
    def _build_tab_eval(self, parent):
        ctrl = tk.Frame(parent, bg=white)
        ctrl.pack(fill="x", pady=(0, 4))
        self.tuner_mode_box = ttk.Combobox(ctrl, state="readonly", width=18, values=[x[0] for x in _MODE_MAP])
        self.tuner_mode_box.current(0)
        self.tuner_mode_box.pack(side="left", padx=(0, 6))
        text(ctrl, "重复", ink, 9).pack(side="left")
        self.tuner_repeats = tk.StringVar(value="1")
        ttk.Entry(ctrl, textvariable=self.tuner_repeats, width=3).pack(side="left", padx=(2, 8))
        self.tuner_use_judge = tk.BooleanVar(value=False)
        tk.Checkbutton(ctrl, text="启用裁判", variable=self.tuner_use_judge, bg=white).pack(side="left")
        self.tuner_judge_box = ttk.Combobox(ctrl, state="readonly", width=20)
        self.tuner_judge_box.pack(side="left", padx=(2, 6))
        action(ctrl, "开始评测", self.tuner_start_eval)
        self.tuner_suggest_btn = ttk.Button(ctrl, text="生成修订建议", command=self.tuner_suggest)
        self.tuner_suggest_btn.pack(side="left", padx=4)

        ctrl2 = tk.Frame(parent, bg=white)
        ctrl2.pack(fill="x", pady=(0, 4))
        text(ctrl2, "历史轮次", ink, 9).pack(side="left")
        self.tuner_run_box = ttk.Combobox(ctrl2, state="readonly", width=34)
        self.tuner_run_box.pack(side="left", padx=(4, 8))
        self.tuner_run_box.bind("<<ComboboxSelected>>", lambda _: self._tuner_pick_run())
        tk.Checkbutton(ctrl2, text="并行加权(机50%+人50%)", variable=self.tuner_parallel, bg=white,
                       command=self.tuner_toggle_parallel).pack(side="left", padx=4)
        tk.Checkbutton(ctrl2, text="盲评模式", variable=self.tuner_blind, bg=white,
                       command=self.tuner_render_run).pack(side="left", padx=4)
        ttk.Button(ctrl2, text="离线重算", command=self.tuner_rescore_current).pack(side="right")

        # Allow longer independent-test confidence intervals to wrap.
        tk.Label(parent, textvariable=self.tuner_kpi, bg="#edf6f5", fg=teal, wraplength=940, justify="left", font=(font, 9, "bold"),
                 anchor="w", padx=8, pady=5).pack(fill="x", pady=(0, 6))

        # Vertical PanedWindow for 900x620 responsiveness
        vpane = ttk.PanedWindow(parent, orient="vertical")
        vpane.pack(fill="both", expand=True)
        top_box = tk.Frame(vpane, bg=white)
        bot_box = tk.Frame(vpane, bg=white)
        vpane.add(top_box, weight=2)
        vpane.add(bot_box, weight=3)

        self.tuner_eval_tree = table(top_box, {"题目": 170, "重复": 45, "基线机分": 75, "增强机分": 75, "人工复核": 85, "胜出": 70, "耗时(s)": 70})
        self.tuner_eval_tree.bind("<<TreeviewSelect>>", lambda _: self.tuner_select_obs())

        # Bottom split: left reply comparison, right human review form
        left = tk.Frame(bot_box, bg=white)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        right = tk.Frame(bot_box, bg=white, width=250)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        self.tuner_cmp_text = ScrolledText(left, height=8, wrap="word", font=(font, 9))
        self.tuner_cmp_text.pack(fill="both", expand=True)
        self.tuner_cmp_text.config(state="disabled")

        text(right, "人工复核 / 并行打分", teal, 9, True).pack(anchor="w", pady=(0, 4))
        self.tuner_rev_a = tk.StringVar()
        self.tuner_rev_d = tk.StringVar()
        self.tuner_rev_win = tk.StringVar(value="")
        self.tuner_rev_note = tk.StringVar()
        self.tuner_rev_lbl_a = tk.StringVar(value="基线人工分 (0-100)")
        self.tuner_rev_lbl_d = tk.StringVar(value="增强人工分 (0-100)")
        for lvar, svar in [(self.tuner_rev_lbl_a, self.tuner_rev_a), (self.tuner_rev_lbl_d, self.tuner_rev_d)]:
            row = tk.Frame(right, bg=white)
            row.pack(fill="x", pady=2)
            tk.Label(row, textvariable=lvar, bg=white, fg=ink, font=(font, 9)).pack(side="left")
            ttk.Entry(row, textvariable=svar, width=8).pack(side="right")
        wrow = tk.Frame(right, bg=white)
        wrow.pack(fill="x", pady=2)
        self.tuner_win_rb_d = tk.Radiobutton(wrow, text="增强(D)胜", variable=self.tuner_rev_win, value="D", bg=white)
        self.tuner_win_rb_d.pack(side="left")
        self.tuner_win_rb_a = tk.Radiobutton(wrow, text="基线(A)胜", variable=self.tuner_rev_win, value="A", bg=white)
        self.tuner_win_rb_a.pack(side="left")
        tk.Radiobutton(wrow, text="平局", variable=self.tuner_rev_win, value="tie", bg=white).pack(side="left")
        text(right, "复核批注（可输入后续修订）", ink, 9).pack(anchor="w", pady=(4, 1))
        ttk.Entry(right, textvariable=self.tuner_rev_note).pack(fill="x", pady=(0, 6))
        brow = tk.Frame(right, bg=white)
        brow.pack(fill="x")
        self.tuner_accept_btn = ttk.Button(brow, text="认可机器分", command=self.tuner_accept_machine)
        self.tuner_accept_btn.pack(side="left")
        action(brow, "保存本题复核", self.tuner_save_review)

    # ------------------------------------------------------------------ Tab 4
    def _build_tab_deliver(self, parent):
        top = tk.Frame(parent, bg=white)
        top.pack(fill="x", pady=(0, 6))
        self.tuner_deliv_badges = tk.StringVar(value="独立测试：未执行   |   产物创建：未创建   |   交付回归：未验证")
        tk.Label(top, textvariable=self.tuner_deliv_badges, bg="#edf6f5", fg=ink, font=(font, 9, "bold"),
                 anchor="w", padx=8, pady=5).pack(fill="x")

        r1 = tk.Frame(parent, bg=white)
        r1.pack(fill="x", pady=4)
        text(r1, "Ollama 派生标签", ink, 9).pack(side="left")
        self.tuner_tag = tk.StringVar()
        ttk.Entry(r1, textvariable=self.tuner_tag, width=26).pack(side="left", padx=(4, 8))
        text(r1, "少样本模式", ink, 9).pack(side="left")
        self.tuner_fs_mode = ttk.Combobox(r1, state="readonly", width=24, values=[x[0] for x in _FS_MODE_MAP])
        self.tuner_fs_mode.current(0)
        self.tuner_fs_mode.pack(side="left", padx=(4, 6))
        self.tuner_fs_mode.bind("<<ComboboxSelected>>", lambda _: self._tuner_update_modelfile_preview())

        r2 = tk.Frame(parent, bg=white)
        r2.pack(fill="x", pady=4)
        action(r2, "派生到 Ollama", self.tuner_create_ollama)
        ttk.Button(r2, text="仅导出 Modelfile", command=self.tuner_export_modelfile).pack(side="left", padx=4)
        ttk.Button(r2, text="导出 LM Studio / llama.cpp 配置包", command=self.tuner_export_bundle).pack(side="left", padx=4)

        r3 = tk.Frame(parent, bg=white)
        r3.pack(fill="x", pady=4)
        text(r3, "交付回归目标", ink, 9).pack(side="left")
        self.tuner_reg_target = ttk.Combobox(r3, state="readonly", width=28)
        self.tuner_reg_target.pack(side="left", padx=(4, 6))
        action(r3, "执行交付回归", self.tuner_run_regression)

        text(parent, "Modelfile / 交付预览（仅固化模型参数，不含评测用 seed 与 max_tokens）", ink, 9, True).pack(anchor="w", pady=(4, 2))
        self.tuner_mf_preview = ScrolledText(parent, height=12, wrap="word", font=(font, 9))
        self.tuner_mf_preview.pack(fill="both", expand=True)
        self.tuner_mf_preview.config(state="disabled")

    # -------------------------------------------------------- Model & Profile
    def tuner_scan_models(self):
        ports = {k: v.get().strip() for k, v in self.ports.items()}
        self.run(lambda: discover(ports), self._tuner_fill_models)

    def _tuner_fill_models(self, inventory):
        self.tuner_choices = [m for m in inventory[0] if m.kind == "llm" and m.state in ("loaded", "single")]
        labels = [f"{m.backend}  /  {m.target}" for m in self.tuner_choices]
        for box in (self.tuner_model, self.tuner_judge_box, self.tuner_reg_target):
            box["values"] = labels
        if labels:
            if self.tuner_model.current() < 0:
                self.tuner_model.current(0)
            if self.tuner_judge_box.current() < 0:
                self.tuner_judge_box.current(0)
            if self.tuner_reg_target.current() < 0:
                self.tuner_reg_target.current(0)
            self._tuner_on_model_change()
        else:
            for box in (self.tuner_model, self.tuner_judge_box, self.tuner_reg_target):
                box.set("未加载对话模型")
            self.tuner_status.set("未发现已加载对话模型，请先在模型中心加载并刷新。")

    def _tuner_selected_model(self, box=None):
        b = box or self.tuner_model
        idx = b.current()
        if idx < 0 or idx >= len(self.tuner_choices):
            return None
        row = self.tuner_choices[idx]
        if self.ports[row.backend].get().strip() != str(row.port):
            return None
        return row

    def _tuner_on_model_change(self):
        row = self._tuner_selected_model()
        if not row:
            return
        low = row.target.lower()
        try:
            mt = int(self.tuner_pvars["max_tokens"].get())
        except ValueError:
            mt = 512
        if any(k in low for k in _REASONING_HINTS) and mt < 2048:
            self.tuner_reason_hint.config(text="提示：检测到推理模型，建议将 max_tokens 调大至 2048+ 以防思考截断。")
        else:
            self.tuner_reason_hint.config(text="")
        if self.tuner_profile:
            self.tuner_tag.set(t.suggest_ollama_tag(row.key, self.tuner_profile["name"], max(1, self.tuner_profile["version"])))
        self._tuner_update_modelfile_preview()

    def _tuner_mark_dirty(self, *_):
        if self.tuner_sys.edit_modified():
            self.tuner_dirty = True
            self.tuner_sys.edit_modified(False)

    def _tuner_set_dirty(self):
        self.tuner_dirty = True

    def _tuner_refresh_profiles(self, select_id=None, preserve_cases=False):
        profiles = self.tuner_store.list_profiles()
        if not profiles:
            p = self.tuner_store.save_profile(t.new_profile("默认代码方案", template="code"))
            profiles = [p]
        self._tuner_profiles_cache = profiles
        self.tuner_prof_box["values"] = [f"{p['name']} (v{p['version']})" for p in profiles]
        idx = 0
        if select_id:
            for i, p in enumerate(profiles):
                if p["id"] == select_id:
                    idx = i
                    break
        self.tuner_prof_box.current(idx)
        self._tuner_load_profile(profiles[idx], preserve_cases=preserve_cases)

    def _tuner_pick_profile(self):
        idx = self.tuner_prof_box.current()
        if 0 <= idx < len(self._tuner_profiles_cache):
            self._tuner_load_profile(self._tuner_profiles_cache[idx])

    def _tuner_load_profile(self, prof, preserve_cases=False):
        same_prof = bool(self.tuner_profile and self.tuner_profile.get("id") == prof.get("id"))
        self.tuner_profile = deepcopy(prof)
        self.tuner_name.set(prof.get("name", ""))
        self.tuner_idea.set(prof.get("idea", ""))
        self.tuner_sys.delete("1.0", "end")
        self.tuner_sys.insert("1.0", prof.get("system_prompt", ""))
        self.tuner_sys.edit_modified(False)
        for key, var in self.tuner_pvars.items():
            val = (prof.get("params") or {}).get(key, t.DEFAULT_PARAMS[key])
            var.set("" if val is None else str(val))
        self._tuner_refill_fs()
        if not (preserve_cases and same_prof):
            ds = self.tuner_store.latest_dataset(prof["dataset_id"])
            self.tuner_cases = deepcopy(ds["cases"]) if ds else deepcopy(prof.get("cases") or [])
            deliveries = self.tuner_store.list_deliveries(prof["id"])
            self.tuner_last_delivery = deliveries[0] if deliveries else None
            self.tuner_last_bundle = Path(self.tuner_last_delivery["bundle_dir"]) if (self.tuner_last_delivery and self.tuner_last_delivery.get("bundle_dir")) else None
        self._tuner_refill_cases()
        self.tuner_dirty = False
        self.tuner_reload_runs()
        self._tuner_on_model_change()

    def _tuner_collect_profile_form(self):
        prof = deepcopy(self.tuner_profile or t.new_profile())
        prof["name"] = self.tuner_name.get().strip() or "未命名方案"
        prof["idea"] = self.tuner_idea.get().strip()
        prof["system_prompt"] = self.tuner_sys.get("1.0", "end").strip()
        raw_p = {}
        for k, var in self.tuner_pvars.items():
            s = var.get().strip()
            raw_p[k] = None if (k == "seed" and not s) else s
        params, warnings = t.validate_params(raw_p)
        prof["params"] = params
        prof["cases"] = [c for c in self.tuner_cases if (c.get("split") or "dev") == "dev"]
        return prof, warnings

    def tuner_new_profile(self):
        p = self.tuner_store.save_profile(t.new_profile("新领域方案", template="custom"))
        self._tuner_refresh_profiles(p["id"])
        self.tuner_status.set("已创建新空白方案。")

    def tuner_apply_template(self):
        key = self.tuner_tpl.get().split("|")[0].strip()
        tpl = t.TEMPLATES.get(key)
        if not tpl:
            return
        if self.tuner_sys.get("1.0", "end").strip():
            if not messagebox.askyesno("套用模板", f"将用「{tpl['label']}」模板覆盖当前系统指令、示例与默认参数，是否继续？", default="no"):
                return
        self.tuner_idea.set(tpl["idea"])
        self.tuner_sys.delete("1.0", "end")
        self.tuner_sys.insert("1.0", tpl["system_prompt"])
        self.tuner_sys.edit_modified(False)
        self.tuner_profile["few_shots"] = deepcopy(tpl["few_shots"])
        self._tuner_refill_fs()
        for k, v in tpl["params"].items():
            self.tuner_pvars[k].set("" if v is None else str(v))
        if not self.tuner_cases:
            self.tuner_cases = deepcopy(tpl["cases"])
            self._tuner_refill_cases()
        self.tuner_dirty = True
        self.tuner_status.set(f"已套用模板「{tpl['label']}」，请点击保存生效。")

    def tuner_save_profile(self):
        try:
            prof, warnings = self._tuner_collect_profile_form()
            saved = self.tuner_store.save_profile(prof)
            self._tuner_refresh_profiles(saved["id"], preserve_cases=True)
            msg = f"已保存「{saved['name']}」v{saved['version']}。"
            if warnings:
                msg += " 提示：" + "；".join(warnings)
            self.tuner_status.set(msg)
            return saved
        except Exception as exc:
            self.tuner_status.set(f"保存失败：{exc}")
            return None

    def tuner_delete_profile(self):
        if not self.tuner_profile:
            return
        if not messagebox.askyesno("删除方案", f"确认删除方案「{self.tuner_profile['name']}」？历史运行记录将保留。", default="no"):
            return
        self.tuner_store.delete_profile(self.tuner_profile["id"])
        self._tuner_refresh_profiles()
        self.tuner_status.set("已删除方案。")

    def tuner_import_json(self):
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if any(isinstance(c, dict) and c.get("split") == "test" for c in (data.get("cases") or [])):
                self.tuner_status.set("禁止通过常规方案导入包含保留测试集（test）的归档文件。")
                return
            migrated = self.tuner_store.migrate_legacy_profile(data)
            migrated["id"] = uuid.uuid4().hex
            saved = self.tuner_store.save_profile(migrated)
            self._tuner_refresh_profiles(saved["id"])
            self.tuner_status.set(f"已导入方案「{saved['name']}」（题目均归入 dev 开发集）。")
        except Exception as exc:
            self.tuner_status.set(f"导入失败：{exc}")

    def tuner_export_json(self):
        prof, _ = self._tuner_collect_profile_form()
        path = filedialog.asksaveasfilename(defaultextension=".json", initialfile=f"{prof['name']}-v{max(1, prof['version'])}.json")
        if path:
            Path(path).write_text(json.dumps(prof, ensure_ascii=False, indent=2), encoding="utf-8")
            self.tuner_status.set("已导出方案 JSON（不含保留测试集与批注）。")

    def _tuner_refill_fs(self):
        self.tuner_fs_tree.delete(*self.tuner_fs_tree.get_children())
        for i, fs in enumerate(self.tuner_profile.get("few_shots") or []):
            self.tuner_fs_tree.insert("", "end", iid=str(i), values=tuple(" ".join(fs[k].split())[:60] for k in ("user", "assistant")))

    def tuner_add_fs(self):
        if len(self.tuner_profile.get("few_shots") or []) >= 8:
            self.tuner_status.set("少样本示例最多支持 8 组。")
            return
        win = tk.Toplevel(self)
        win.title("添加少样本示例")
        win.geometry("480x280")
        text(win, "用户输入 (User)").pack(anchor="w", padx=10, pady=(8, 2))
        u_box = ScrolledText(win, height=4, wrap="word")
        u_box.pack(fill="x", padx=10)
        text(win, "期望回复 (Assistant)").pack(anchor="w", padx=10, pady=(6, 2))
        a_box = ScrolledText(win, height=4, wrap="word")
        a_box.pack(fill="x", padx=10)
        def ok():
            u = u_box.get("1.0", "end").strip()
            a = a_box.get("1.0", "end").strip()
            if u:
                self.tuner_profile.setdefault("few_shots", []).append({"user": u, "assistant": a})
                self._tuner_refill_fs()
                self.tuner_dirty = True
            win.destroy()
        ttk.Button(win, text="确定", command=ok).pack(pady=8)

    def tuner_del_fs(self):
        sel = self.tuner_fs_tree.selection()
        if sel:
            idx = int(sel[0])
            del self.tuner_profile["few_shots"][idx]
            self._tuner_refill_fs()
            self.tuner_dirty = True

    def tuner_draft(self):
        row = self._tuner_selected_model()
        if not row:
            self.tuner_status.set("请先刷新并选择已加载的基座模型。")
            return
        idea = self.tuner_idea.get().strip()
        tpl_key = self.tuner_tpl.get().split("|")[0].strip()
        def done(res):
            preview = f"系统指令：\n{res['system_prompt'][:260]}\n\n示例数：{len(res['few_shots'])}  开发题数：{len(res['cases'])}\n参数：{res['params']}"
            if res["warnings"]:
                preview += "\n提示：" + "；".join(res["warnings"])
            if messagebox.askyesno("应用起草方案", preview + "\n\n确认填充到当前表单？", default="no"):
                self.tuner_sys.delete("1.0", "end")
                self.tuner_sys.insert("1.0", res["system_prompt"])
                self.tuner_sys.edit_modified(False)
                self.tuner_profile["few_shots"] = res["few_shots"]
                self._tuner_refill_fs()
                for k, v in res["params"].items():
                    self.tuner_pvars[k].set("" if v is None else str(v))
                if res["cases"]:
                    self.tuner_cases.extend(res["cases"])
                    self._tuner_refill_cases()
                self.tuner_dirty = True
                self.tuner_status.set("已应用起草内容，请检查后保存。")
        self.run(lambda: t.draft_profile(row, idea, tpl_key), done)

    # ------------------------------------------------------------------ Tab 2 ops
    def _tuner_refill_cases(self):
        self.tuner_case_tree.delete(*self.tuner_case_tree.get_children())
        dev_n = test_n = 0
        for i, c in enumerate(self.tuner_cases):
            sp = c.get("split", "dev")
            dev_n += sp == "dev"
            test_n += sp == "test"
            mode = (c.get("comparison") or {}).get("mode", "rules_only")
            self.tuner_case_tree.insert("", "end", iid=str(i),
                values=(sp, c.get("group_id", ""), c.get("title", c.get("id")), mode, "★" if c.get("critical") else ""))
        ver = self.tuner_profile.get("dataset_version", 0) if self.tuner_profile else 0
        self.tuner_ds_info.set(f"开发 {dev_n} 题 · 保留 {test_n} 题 · 冻结版本 v{ver}")

    def _tuner_load_case_editor(self):
        sel = self.tuner_case_tree.selection()
        if not sel:
            return
        c = self.tuner_cases[int(sel[0])]
        if c.get("split") == "test":
            if not messagebox.askyesno("查看保留测试题", "该题属于保留测试集（test），仅供独立验收，请勿用于调优提示词。是否查看？", default="no"):
                self.tuner_case_tree.selection_remove(sel)
                return
        self.tc_vars["title"].set(c.get("title", ""))
        self.tc_vars["split"].set(c.get("split", "dev"))
        self.tc_vars["group_id"].set(c.get("group_id", ""))
        cmp_c = c.get("comparison") or {}
        self.tc_vars["mode"].set(cmp_c.get("mode", "rules_only"))
        self.tc_vars["critical"].set(bool(c.get("critical", False)))
        self.tc_prompt.delete("1.0", "end")
        self.tc_prompt.insert("1.0", c.get("prompt", ""))
        rules = c.get("rules") or {}
        self.tc_vars["must_include"].set(",".join(rules.get("must_include") or []))
        self.tc_vars["must_exclude"].set(",".join(rules.get("must_exclude") or []))
        self.tc_vars["regex"].set(rules.get("regex") or "")
        self.tc_vars["json_valid"].set(bool(rules.get("json_valid", False)))
        self.tc_vars["json_keys"].set(",".join(rules.get("json_keys") or []))
        self.tc_vars["max_chars"].set("" if rules.get("max_chars") is None else str(rules["max_chars"]))
        self.tc_vars["required_checks"].set(",".join(c.get("required_checks") or []))
        exp = c.get("expected")
        self.tc_vars["expected"].set("" if exp is None else (exp if isinstance(exp, str) else json.dumps(exp, ensure_ascii=False)))
        self.tc_vars["abs_tolerance"].set(json.dumps(cmp_c.get("abs_tolerance") or {}, ensure_ascii=False))
        self.tc_vars["critical_fields"].set(",".join(cmp_c.get("critical_fields") or []))
        self.tc_vars["allow_extra"].set(bool(cmp_c.get("allow_extra", True)))
        self.tc_vars["rubric"].set(c.get("rubric") or "")

    def tuner_add_case(self):
        cid = f"case-{uuid.uuid4().hex[:6]}"
        self.tuner_cases.append(t.validate_case({
            "id": cid, "group_id": f"grp-{cid}", "source": "manual", "split": "dev",
            "title": f"新测试题 {len(self.tuner_cases) + 1}", "prompt": "请填写测试题干",
            "rules": {}, "required_checks": [], "comparison": {"mode": "rubric"}, "rubric": "回答准确简洁",
        }))
        self._tuner_refill_cases()
        self.tuner_dirty = True

    def tuner_del_case(self):
        sel = self.tuner_case_tree.selection()
        if sel:
            del self.tuner_cases[int(sel[0])]
            self._tuner_refill_cases()
            self.tuner_dirty = True

    def tuner_save_case_edit(self):
        sel = self.tuner_case_tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        old = self.tuner_cases[idx]
        mode = self.tc_vars["mode"].get()
        exp_raw = self.tc_vars["expected"].get().strip()
        try:
            if mode == "fields" and exp_raw:
                expected, exp_err = t.parse_strict_json(exp_raw, strip_fence=False)
                if exp_err:
                    raise ValueError(f"参考答案 JSON 无效：{exp_err}")
            else:
                expected = exp_raw if mode == "exact" else None
            tol_raw = self.tc_vars["abs_tolerance"].get().strip()
            if tol_raw:
                tol, tol_err = t.parse_strict_json(tol_raw, strip_fence=False)
                if tol_err:
                    raise ValueError(f"容差 JSON 无效：{tol_err}")
            else:
                tol = {}
            mc_raw = self.tc_vars["max_chars"].get().strip()
            updated = t.validate_case({
                "id": old["id"],
                "source": old.get("source", "manual"),
                "title": self.tc_vars["title"].get().strip() or old["id"],
                "split": self.tc_vars["split"].get(),
                "group_id": self.tc_vars["group_id"].get().strip() or old["id"],
                "prompt": self.tc_prompt.get("1.0", "end").strip(),
                "rules": {
                    "must_include": [x.strip() for x in self.tc_vars["must_include"].get().split(",") if x.strip()],
                    "must_exclude": [x.strip() for x in self.tc_vars["must_exclude"].get().split(",") if x.strip()],
                    "regex": self.tc_vars["regex"].get().strip(),
                    "json_valid": self.tc_vars["json_valid"].get(),
                    "json_keys": [x.strip() for x in self.tc_vars["json_keys"].get().split(",") if x.strip()],
                    "max_chars": int(mc_raw) if mc_raw else None,
                },
                "required_checks": [x.strip() for x in self.tc_vars["required_checks"].get().split(",") if x.strip()],
                "expected": expected,
                "comparison": {
                    "mode": mode, "abs_tolerance": tol,
                    "critical_fields": [x.strip() for x in self.tc_vars["critical_fields"].get().split(",") if x.strip()],
                    "allow_extra": self.tc_vars["allow_extra"].get(),
                },
                "rubric": self.tc_vars["rubric"].get().strip(),
                "critical": self.tc_vars["critical"].get(),
            })
            self.tuner_cases[idx] = updated
            self._tuner_refill_cases()
            self.tuner_dirty = True
            self.tuner_status.set(f"已更新测试题「{updated['title']}」。")
        except Exception as exc:
            self.tuner_status.set(f"题目校验失败：{exc}")

    def tuner_auto_split(self):
        try:
            self.tuner_cases, meta = t.split_dataset_by_group(self.tuner_cases, seed=42, dev_ratio=0.8)
            self._tuner_refill_cases()
            self.tuner_dirty = True
            self.tuner_status.set(f"已按组划分：dev {meta['dev_count']} 题（{meta['dev_groups']} 组），test {meta['test_count']} 题（{meta['test_groups']} 组）。")
        except Exception as exc:
            self.tuner_status.set(f"划分失败：{exc}")

    def tuner_check_leak(self):
        prof, _ = self._tuner_collect_profile_form()
        cases = deepcopy(self.tuner_cases)
        shots = deepcopy(prof["few_shots"])
        self.run(lambda: t.check_leakage(cases, prof["system_prompt"], shots),
                 self._tuner_show_leaks)

    def _tuner_show_leaks(self, rep):
        if not rep["hard_leaks"] and not rep["near_duplicates"] and not rep["short_matches"]:
            self.tuner_status.set("查重通过：未发现跨集组号/题干泄漏或疑似改写。")
            return
        lines = [f"[硬泄漏] {x['detail']}" for x in rep["hard_leaks"]]
        lines += [f"[短题干命中系统指令] {cid}" for cid in rep["short_matches"]]
        lines += [f"[疑似改写 {x['similarity']:.0%}] test:{x['test_id']} ≈ dev:{x['dev_id']}" for x in rep["near_duplicates"]]
        messagebox.showwarning("查重报告", "\n".join(lines[:20]))

    def tuner_freeze_ds(self):
        if not self.tuner_profile:
            return
        try:
            prof, _ = self._tuner_collect_profile_form()
            rep = t.check_leakage(self.tuner_cases, prof["system_prompt"], prof["few_shots"], include_near=False)
            if rep["hard_leaks"]:
                raise ValueError(f"存在 {len(rep['hard_leaks'])} 处跨集硬泄漏，请先清理后再冻结")
            latest = self.tuner_store.latest_dataset(self.tuner_profile["dataset_id"])
            next_ver = max((latest["version"] if latest else 0), int(self.tuner_profile.get("dataset_version", 0))) + 1
            ds = t.freeze_dataset(self.tuner_profile["dataset_id"], next_ver, self.tuner_cases, split_seed=42)
            self.tuner_store.save_dataset(ds)
            self.tuner_profile["dataset_version"] = next_ver
            self.tuner_save_profile()
            self._tuner_refill_cases()
            self.tuner_status.set(f"题集已冻结为 v{next_ver}（SHA-256: {ds['digest'][:12]}）。")
        except Exception as exc:
            self.tuner_status.set(f"冻结失败：{exc}")

    # ------------------------------------------------------------------ Tab 3 ops
    def tuner_stop(self):
        if self.busy:
            self.tuner_cancel.set()
            self.tuner_status.set("正在停止，等待当前请求返回后保存已完成部分…")

    def tuner_start_eval(self):
        if self.busy:
            return
        if self.tuner_dirty:
            if not messagebox.askyesno("保存未提交修改", "当前方案有未保存修改，是否先保存为新版本再开始评测？", default="yes"):
                return
            if not self.tuner_save_profile():
                return
        row = self._tuner_selected_model()
        if not row:
            self.tuner_status.set("请先刷新并选择已加载的基座模型。")
            return
        judge_row = self._tuner_selected_model(self.tuner_judge_box) if self.tuner_use_judge.get() else None
        if judge_row and judge_row == row:
            self.tuner_status.set("提示：裁判与基座为同一模型，可能存在自评偏置，建议结合人工复核。")
        mode = dict(_MODE_MAP).get(self.tuner_mode_box.get(), "quick_ab")
        try:
            repeats = max(1, min(10, int(self.tuner_repeats.get())))
        except ValueError:
            self.tuner_status.set("重复次数需为 1–10 的整数。")
            return

        prof = deepcopy(self.tuner_profile)
        latest_ds = self.tuner_store.latest_dataset(prof["dataset_id"])
        try:
            cur_validated = [t.validate_case(c) for c in self.tuner_cases]
            t.validate_case_ids(cur_validated)
        except ValueError as exc:
            self.tuner_status.set(str(exc))
            return
        if mode == "independent_test":
            rep = t.check_leakage(cur_validated, prof["system_prompt"], prof["few_shots"], include_near=False)
            if rep["hard_leaks"]:
                self.tuner_status.set(f"检测到 {len(rep['hard_leaks'])} 处跨集泄漏，已阻止独立测试。")
                return
            if rep["short_matches"] and not messagebox.askyesno(
                "复核短题干", f"以下测试题出现在系统指令中：{rep['short_matches'][:20]}。确认无泄漏并继续？"
            ):
                return
        need_freeze = (latest_ds is None) or (t.sha256_json(latest_ds.get("cases") or []) != t.sha256_json(cur_validated))
        next_ver = max((latest_ds["version"] if latest_ds else 0), int(prof.get("dataset_version", 0))) + 1
        ds = t.freeze_dataset(prof["dataset_id"], next_ver, cur_validated) if need_freeze else latest_ds
        try:
            plan = t.build_plan(prof, ds, mode=mode, repeat_count=repeats, judge_row=judge_row)
        except Exception as exc:
            self.tuner_status.set(str(exc))
            return

        budget = t.estimate_budget(plan)
        is_retest = False
        fps = t.exposure_fingerprints(ds) if mode == "independent_test" else []
        if mode == "independent_test":
            if self.tuner_store.find_exposures(fps):
                is_retest = True
            note = "（注意：该保留集此前已曝光，本轮将标为复测）" if is_retest else "（首次独立测试，派发首个请求前将记录曝光）"
            if not messagebox.askyesno("确认独立测试",
                f"模式：{mode} · 题数：{len(plan['cases'])} · 重复：{repeats}\n"
                f"预计受测调用：{budget['infer_calls']} 次，裁判最多：{budget['max_judge_calls']} 次\n{note}\n开始执行？",
                default="yes"):
                return
        if need_freeze:
            self.tuner_store.save_dataset(ds)
            prof["dataset_version"] = next_ver
            saved_prof = self.tuner_store.save_profile(prof)
            prof = saved_prof
            self.tuner_profile = deepcopy(saved_prof)

        rid = f"run-{uuid.uuid4().hex[:12]}"
        self.tuner_run_id = rid
        self.tuner_cancel.clear()
        self.tuner_progress = queue.SimpleQueue()
        self.tuner_obs_queue = queue.SimpleQueue()
        blind_map = {f"{c['id']}:{r}": random.choice([("A", "D"), ("D", "A")]) for r in range(repeats) for c in plan["cases"]}
        started_at = int(time.time())

        # Persist initial snapshot, running run, and held-out exposures on Tk thread BEFORE background inference
        init_snap = t.build_snapshot(
            plan, prof, ds,
            {"backend": row.backend, "port": row.port, "model": row.key, "target": row.target},
            {"backend": judge_row.backend, "port": judge_row.port, "model": judge_row.key} if judge_row else None,
            blind_map=blind_map,
        )
        self.tuner_store.save_snapshot(init_snap)
        if mode == "independent_test":
            self.tuner_store.record_exposures(fps, rid, created_at=started_at)
        self.tuner_store.save_run({
            "id": rid, "profile_id": prof["id"], "profile_name": prof["name"],
            "profile_version": prof["version"], "snapshot_id": init_snap["id"],
            "purpose": plan["purpose"], "mode": mode, "is_retest": is_retest,
            "status": "running", "abort_reason": "",
            "created_at": started_at, "finished_at": None,
            "parallel_weight": self.tuner_parallel.get(),
            "summary": t.summarize_run(plan, [], [], parallel_weight=self.tuner_parallel.get(), run_status="running", is_retest=is_retest),
        })

        def work():
            t_meta = t.check_local_model(row)
            j_meta = t.check_local_model(judge_row) if judge_row else None
            snap = t.build_snapshot(plan, prof, ds, t_meta, j_meta, blind_map=blind_map)
            res = t.run_experiment(
                plan, snap, row, judge_row=judge_row,
                stop=self.tuner_cancel.is_set,
                progress=self.tuner_progress.put,
                on_observation=self.tuner_obs_queue.put,
                run_id=rid,
            )
            return snap, res

        def done(payload):
            snap, res = payload
            if res["id"] != self.tuner_run_id:
                return
            self.poll_tuner()
            self.tuner_store.save_snapshot(snap)
            for obs in res["observations"]:
                self.tuner_store.save_observation(obs)
            summary = t.summarize_run(plan, res["observations"], [], parallel_weight=self.tuner_parallel.get(),
                                      run_status=res["status"], is_retest=is_retest)
            self.tuner_store.save_run({
                "id": rid, "profile_id": prof["id"], "profile_name": prof["name"],
                "profile_version": prof["version"], "snapshot_id": snap["id"],
                "purpose": plan["purpose"], "mode": mode, "is_retest": is_retest,
                "status": res["status"], "abort_reason": res["abort_reason"],
                "created_at": started_at, "finished_at": int(time.time()),
                "parallel_weight": self.tuner_parallel.get(), "summary": summary,
            })
            self.tuner_store.prune_runs()
            self.tuner_reload_runs(rid)
            self.tuner_status.set(f"评测结束（{res['status']}）· {summary['verdict']['label']}")

        self.run(work, done)

    def tuner_reload_runs(self, select_run_id=None):
        if not self.tuner_profile:
            return
        runs = self.tuner_store.list_runs(self.tuner_profile["id"])
        self._tuner_runs_cache = runs
        self.tuner_run_box["values"] = [
            f"{stamp(r['created_at'])} · v{r.get('profile_version', 1)} · {r.get('purpose', 'dev')} · {r.get('status', '')}"
            for r in runs
        ]
        if not runs:
            self.tuner_active_run = None
            self.tuner_eval_tree.delete(*self.tuner_eval_tree.get_children())
            self.tuner_kpi.set("暂无评测记录 · 仅开发评测")
            return
        idx = 0
        if select_run_id:
            for i, r in enumerate(runs):
                if r["id"] == select_run_id:
                    idx = i
                    break
        self.tuner_run_box.current(idx)
        self._tuner_load_run(runs[idx])

    def _tuner_pick_run(self):
        idx = self.tuner_run_box.current()
        if 0 <= idx < len(self._tuner_runs_cache):
            self._tuner_load_run(self._tuner_runs_cache[idx])

    def _tuner_load_run(self, run):
        self.tuner_active_run = deepcopy(run)
        self.tuner_active_snap = self.tuner_store.get_snapshot(run["snapshot_id"]) if run.get("snapshot_id") else None
        self.tuner_active_obs = self.tuner_store.list_observations(run["id"])
        self.tuner_active_reviews = self.tuner_store.list_reviews(run["id"])
        self.tuner_parallel.set(bool(run.get("parallel_weight", False)))
        self.tuner_blind_order = (self.tuner_active_snap or {}).get("blind_map") or {}
        is_dev = run.get("purpose", "dev") != "independent_test"
        self.tuner_suggest_btn.config(state="normal" if is_dev else "disabled")
        self.tuner_render_run()
        self._tuner_update_delivery_badges()

    def tuner_render_run(self):
        run = self.tuner_active_run
        if not run:
            return
        s = run.get("summary") or {}
        ad = (s.get("pairs") or {}).get("A_vs_D") or {}
        a_arm = (s.get("arms") or {}).get("A") or {}
        d_arm = (s.get("arms") or {}).get("D") or {}
        fmt = lambda v, suf="": "—" if v is None else f"{v:.1f}{suf}"
        verdict_lbl = (s.get("verdict") or {}).get("label", "仅开发评测")
        interval = ad.get("delta_ci95_pp")
        if interval:
            verdict_lbl += f" · 95% CI [{interval[0]:.1f}, {interval[1]:.1f}] pp"
        self.tuner_kpi.set(
            f"{verdict_lbl}  |  全量通过率 {fmt(a_arm.get('full_pass_rate'), '%')} → {fmt(d_arm.get('full_pass_rate'), '%')} "
            f"({fmt(ad.get('pass_rate_delta_pp'), 'pp')})  |  覆盖 {fmt(ad.get('comparable_coverage'), '%')}  |  "
            f"机分 {fmt(ad.get('machine_baseline'))}→{fmt(ad.get('machine_enhanced'))}  |  "
            f"综合 {fmt(ad.get('final_baseline'))}→{fmt(ad.get('final_enhanced'))}  |  已复核 {s.get('reviewed_count', 0)}"
        )

        self.tuner_eval_tree.delete(*self.tuner_eval_tree.get_children())
        obs_by_key = {(o["case_id"], int(o.get("repeat_index", 0)), o["arm_id"]): o for o in self.tuner_active_obs}
        rev_map = t.tuner_score._latest_reviews(self.tuner_active_reviews) if hasattr(t, "tuner_score") else {}
        if not rev_map:
            for rv in self.tuner_active_reviews:
                rev_map[rv["target_id"]] = rv
        cases = ((self.tuner_active_snap or {}).get("plan") or {}).get("cases") or []
        repeats = max(1, int((((self.tuner_active_snap or {}).get("plan") or {}).get("repeat_count")) or 1))
        blind = self.tuner_blind.get()
        for r in range(repeats):
            for c in cases:
                tid = f"{c['id']}:{r}"
                oa = obs_by_key.get((c["id"], r, "A"))
                od = obs_by_key.get((c["id"], r, "D"))
                rv = rev_map.get(tid)
                reviewed = rv and rv.get("status") == "reviewed"
                hide = blind and not reviewed
                ma = "盲评" if hide else fmt(oa.get("machine_score") if oa else None)
                md = "盲评" if hide else fmt(od.get("machine_score") if od else None)
                h_txt = "已复核" if reviewed else "待复核"
                win = rv.get("winner", "") if reviewed else ""
                sec = fmt(od.get("seconds") if od else None)
                self.tuner_eval_tree.insert("", "end", iid=tid, values=(c.get("title", c["id"]), r + 1, ma, md, h_txt, win, sec))

    def tuner_select_obs(self):
        sel = self.tuner_eval_tree.selection()
        if not sel or not self.tuner_active_run:
            return
        tid = sel[0]
        cid, rep_s = tid.rsplit(":", 1)
        rep = int(rep_s)
        obs_by_key = {(o["case_id"], int(o.get("repeat_index", 0)), o["arm_id"]): o for o in self.tuner_active_obs}
        oa = obs_by_key.get((cid, rep, "A")) or {}
        od = obs_by_key.get((cid, rep, "D")) or {}
        rev = None
        for rv in self.tuner_active_reviews:
            if rv.get("target_id") == tid:
                rev = rv
        reviewed = bool(rev and rev.get("status") == "reviewed")
        blind = self.tuner_blind.get() and not reviewed
        pair = self.tuner_blind_order.get(tid, ("A", "D")) if blind else ("A", "D")
        left_arm, right_arm = pair
        left_obs = oa if left_arm == "A" else od
        right_obs = od if right_arm == "D" else oa
        lbl_l = "方案 1（盲评）" if blind else "原模型基线 (A)"
        lbl_r = "方案 2（盲评）" if blind else "增强候选 (D)"
        self.tuner_rev_lbl_a.set("方案 1 人工分" if blind else "基线 (A) 人工分")
        self.tuner_rev_lbl_d.set("方案 2 人工分" if blind else "增强 (D) 人工分")
        self.tuner_win_rb_a.config(text="方案 1 胜" if blind else "基线(A)胜")
        self.tuner_win_rb_d.config(text="方案 2 胜" if blind else "增强(D)胜")
        self.tuner_accept_btn.config(state="disabled" if blind else "normal")

        lines = [f"【题干】{oa.get('prompt') or od.get('prompt') or ''}\n"]
        for lbl, o in [(lbl_l, left_obs), (lbl_r, right_obs)]:
            lines.append(f"=== {lbl} ===")
            if o.get("error"):
                lines.append(f"[错误] {o['error']}")
            else:
                lines.append(o.get("text") or "")
            if not blind:
                r_det = "; ".join(f"{x[1]}:{x[2]}" for x in (o.get("rule_details") or []))
                if r_det:
                    lines.append(f"[规则] {r_det}")
                if o.get("judge_score") is not None or o.get("judge_error"):
                    lines.append(f"[裁判] {o.get('judge_score')} · {o.get('judge_reason') or o.get('judge_error')}")
            lines.append("")
        self.tuner_cmp_text.config(state="normal")
        self.tuner_cmp_text.delete("1.0", "end")
        self.tuner_cmp_text.insert("end", "\n".join(lines))
        self.tuner_cmp_text.config(state="disabled")

        scores = (rev.get("scores") or {}) if rev else {}
        self.tuner_rev_a.set("" if scores.get(left_arm) is None else str(scores[left_arm]))
        self.tuner_rev_d.set("" if scores.get(right_arm) is None else str(scores[right_arm]))
        self.tuner_rev_win.set((rev.get("winner") or "") if rev else "")
        self.tuner_rev_note.set((rev.get("note") or "") if rev else "")

    def tuner_accept_machine(self):
        sel = self.tuner_eval_tree.selection()
        if not sel or not self.tuner_active_run:
            return
        tid = sel[0]
        cid, rep_s = tid.rsplit(":", 1)
        rep = int(rep_s)
        prev_rev = [r for r in self.tuner_active_reviews if r.get("target_id") == tid]
        if self.tuner_blind.get() and not (prev_rev and prev_rev[-1].get("status") == "reviewed"):
            self.tuner_status.set("盲评隐藏机器分期间不可点击「认可机器分」，请独立评分或关闭盲评。")
            return
        obs_by_key = {(o["case_id"], int(o.get("repeat_index", 0)), o["arm_id"]): o for o in self.tuner_active_obs}
        ma = (obs_by_key.get((cid, rep, "A")) or {}).get("machine_score")
        md = (obs_by_key.get((cid, rep, "D")) or {}).get("machine_score")
        self._commit_review(tid, cid, rep, {"A": ma, "D": md}, self.tuner_rev_win.get(), self.tuner_rev_note.get(), "accepted_machine")

    def tuner_save_review(self):
        sel = self.tuner_eval_tree.selection()
        if not sel or not self.tuner_active_run:
            return
        tid = sel[0]
        cid, rep_s = tid.rsplit(":", 1)
        rep = int(rep_s)
        prev_rev = [r for r in self.tuner_active_reviews if r.get("target_id") == tid]
        blind = self.tuner_blind.get() and not (prev_rev and prev_rev[-1].get("status") == "reviewed")
        left_arm, right_arm = self.tuner_blind_order.get(tid, ("A", "D")) if blind else ("A", "D")
        scores = {}
        try:
            for arm, var in [(left_arm, self.tuner_rev_a), (right_arm, self.tuner_rev_d)]:
                raw = var.get().strip()
                if raw:
                    val = float(raw)
                    if not 0 <= val <= 100:
                        raise ValueError("人工分需在 0–100 之间")
                    scores[arm] = val
        except ValueError as exc:
            self.tuner_status.set(str(exc))
            return
        win = self.tuner_rev_win.get()
        if blind and win in ("A", "D"):
            win = left_arm if win == "A" else right_arm
        self._commit_review(tid, cid, rep, scores, win, self.tuner_rev_note.get().strip(), "human")

    def _commit_review(self, tid, cid, rep, scores, winner, note, source):
        run = deepcopy(self.tuner_active_run)
        existing = [r for r in self.tuner_active_reviews if r.get("target_id") == tid]
        next_rev = max((int(r.get("revision", 0)) for r in existing), default=0) + 1
        review = {
            "run_id": run["id"], "target_id": tid, "case_id": cid, "repeat_index": rep,
            "revision": next_rev, "status": "reviewed",
            "scores": {k: v for k, v in scores.items() if v is not None},
            "winner": winner, "note": note, "source": source,
            "parallel_weight": self.tuner_parallel.get(), "created_at": int(time.time()),
        }
        all_revs = self.tuner_active_reviews + [review]
        plan = (self.tuner_active_snap or {}).get("plan") or {}
        run["summary"] = t.summarize_run(plan, self.tuner_active_obs, all_revs,
                                         parallel_weight=self.tuner_parallel.get(),
                                         run_status=run.get("status", "completed"),
                                         is_retest=bool(run.get("is_retest", False)))
        if run.get("status") == "awaiting_review" and all(a.get("pending", 0) == 0 for a in run["summary"]["arms"].values()):
            run["status"] = "completed"
        self.tuner_store.append_review_and_update_run(review, run)
        self._tuner_load_run(run)
        self.tuner_eval_tree.selection_set(tid)
        self.tuner_select_obs()
        self.tuner_status.set("本题复核已保存并刷新汇总指标。")

    def tuner_toggle_parallel(self):
        if not self.tuner_active_run or not self.tuner_active_snap:
            return
        run = deepcopy(self.tuner_active_run)
        run["parallel_weight"] = self.tuner_parallel.get()
        run["summary"] = t.summarize_run(
            self.tuner_active_snap["plan"], self.tuner_active_obs, self.tuner_active_reviews,
            parallel_weight=run["parallel_weight"], run_status=run.get("status", "completed"),
            is_retest=bool(run.get("is_retest", False)),
        )
        self.tuner_store.save_run(run)
        self.tuner_active_run = run
        self.tuner_render_run()

    def tuner_rescore_current(self):
        if not self.tuner_active_run or not self.tuner_active_snap:
            return
        res = t.rescore_offline(
            self.tuner_active_snap, self.tuner_active_obs, self.tuner_active_reviews,
            parallel_weight=self.tuner_parallel.get(),
            run_status=self.tuner_active_run.get("status", "completed"),
            is_retest=bool(self.tuner_active_run.get("is_retest", False)),
        )
        run = deepcopy(self.tuner_active_run)
        run["summary"] = res["summary"]
        self.tuner_store.save_run(run)
        self._tuner_load_run(run)
        self.tuner_status.set("已按原始快照完成离线重算。")

    def tuner_suggest(self):
        if not self.tuner_active_run or self.tuner_active_run.get("purpose") == "independent_test":
            self.tuner_status.set("修订建议仅对开发集评测开放。")
            return
        row = self._tuner_selected_model()
        if not row:
            self.tuner_status.set("请先选择已加载的本机模型。")
            return
        prof, _ = self._tuner_collect_profile_form()
        obs = deepcopy(self.tuner_active_obs)
        revs = deepcopy(self.tuner_active_reviews)
        def done(sugg):
            msg = f"诊断：{sugg['diagnosis']}\n\n新系统指令预览：\n{sugg['system_prompt'][:260]}\n\n示例数：{len(sugg['few_shots'])}  参数：{sugg['params']}\n确认应用并保存为新版本？"
            if messagebox.askyesno("应用修订建议", msg, default="no"):
                self.tuner_sys.delete("1.0", "end")
                self.tuner_sys.insert("1.0", sugg["system_prompt"])
                self.tuner_sys.edit_modified(False)
                self.tuner_profile["few_shots"] = sugg["few_shots"]
                self._tuner_refill_fs()
                for k, v in sugg["params"].items():
                    self.tuner_pvars[k].set("" if v is None else str(v))
                self.tuner_save_profile()
        self.run(lambda: t.suggest_revision(row, prof, obs, revs), done)

    # ------------------------------------------------------------------ Tab 4 ops
    def _tuner_on_tab_change(self):
        if self.tuner_tabs.index("current") == 3:
            self._tuner_update_modelfile_preview()
            self._tuner_update_delivery_badges()

    def _tuner_update_delivery_badges(self):
        runs = self.tuner_store.list_runs(self.tuner_profile["id"]) if self.tuner_profile else []
        cur_ver = self.tuner_profile.get("version") if self.tuner_profile else None
        ind = next((r for r in runs if r.get("purpose") == "independent_test"), None)
        if not ind:
            ind_txt = "未执行（仅开发评测）"
        elif self.tuner_dirty or ind.get("profile_version") != cur_ver:
            ind_txt = f"当前版本未验证（上次为 v{ind.get('profile_version')}）"
        else:
            ind_txt = (ind.get("summary") or {}).get("verdict", {}).get("label", "未执行")
        del_txt = self.tuner_last_delivery.get("label", "未创建") if self.tuner_last_delivery else "未创建"
        reg_txt = (self.tuner_last_delivery or {}).get("regression_label", "未验证")
        self.tuner_deliv_badges.set(f"独立测试：{ind_txt}   |   产物创建：{del_txt}   |   交付回归：{reg_txt}")

    def _tuner_update_modelfile_preview(self):
        if not hasattr(self, "tuner_mf_preview"):
            return
        prof, _ = self._tuner_collect_profile_form()
        row = self._tuner_selected_model()
        base = row.key if row else "base-model:latest"
        fs_mode = dict(_FS_MODE_MAP).get(self.tuner_fs_mode.get(), "native_messages")
        try:
            mf = t.build_modelfile(base, prof, few_shot_mode=fs_mode)
        except ValueError as exc:
            mf = f"# 预览校验失败：{exc}"
        self.tuner_mf_preview.config(state="normal")
        self.tuner_mf_preview.delete("1.0", "end")
        self.tuner_mf_preview.insert("end", mf)
        self.tuner_mf_preview.config(state="disabled")

    def tuner_create_ollama(self):
        row = self._tuner_selected_model()
        if not row or row.backend != OLLAMA:
            self.tuner_status.set("请在顶部选择已加载的 Ollama 基座模型。")
            return
        prof, _ = self._tuner_collect_profile_form()
        tag = self.tuner_tag.get().strip()
        fs_mode = dict(_FS_MODE_MAP).get(self.tuner_fs_mode.get(), "native_messages")
        try:
            target_norm = t.normalize_ollama_tag(tag)
            if target_norm == t.normalize_ollama_tag(row.key):
                self.tuner_status.set("禁止覆盖原始基座模型标签，请修改派生标签名。")
                return
        except ValueError as exc:
            self.tuner_status.set(str(exc))
            return

        # Pre-check existing tag digest for explicit secondary overwrite confirmation
        allow_digest = None
        try:
            from engines import Client as _Client
            tags = _Client(OLLAMA, row.port).call("/api/tags").get("models") or []
            existing = next((m for m in tags if m.get("name") and t.normalize_ollama_tag(m["name"]) == target_norm), None)
            if existing:
                cur_d = existing.get("digest", "")
                if not messagebox.askyesno("目标标签已存在 · 二次确认",
                    f"目标标签 {target_norm} 已存在（当前摘要 {cur_d[:18]}）。\n确认覆盖该已有标签？", default="no"):
                    return
                allow_digest = cur_d
        except Exception:
            pass

        if not messagebox.askyesno("确认派生 Ollama 模型", f"基座：{row.key}\n新标签：{target_norm}\n少样本模式：{fs_mode}\n不修改原模型，确认创建？", default="no"):
            return
        def done(res):
            deliv_rec = {
                "id": f"del-{uuid.uuid4().hex[:10]}", "profile_id": prof["id"],
                "run_id": (self.tuner_active_run or {}).get("id"), "created_at": int(time.time()),
                "kind": "ollama", "tag": res["tag"], "label": f"已派生 {res['tag']}",
                "digest": res["digest"], "config_mismatches": res["config_mismatches"],
                "regression_label": "未验证",
            }
            self.tuner_last_delivery = deliv_rec
            self.tuner_store.save_delivery(deliv_rec)
            self._tuner_update_delivery_badges()
            self.tuner_status.set(f"已创建本地模型 {res['tag']}，请刷新模型并执行交付回归验证。")
        self.run(lambda: t.create_ollama_model(row, target_norm, prof, few_shot_mode=fs_mode, allow_overwrite_digest=allow_digest), done)

    def tuner_export_modelfile(self):
        prof, _ = self._tuner_collect_profile_form()
        row = self._tuner_selected_model()
        fs_mode = dict(_FS_MODE_MAP).get(self.tuner_fs_mode.get(), "native_messages")
        try:
            mf = t.build_modelfile(row.key if row else "base-model:latest", prof, few_shot_mode=fs_mode)
        except ValueError as exc:
            self.tuner_status.set(str(exc))
            return
        path = filedialog.asksaveasfilename(initialfile="Modelfile")
        if path:
            Path(path).write_text(mf, encoding="utf-8")
            self.tuner_status.set("已导出 Modelfile。")

    def tuner_export_bundle(self):
        parent = filedialog.askdirectory(title="选择配置包导出的上级目录")
        if not parent:
            return
        prof, _ = self._tuner_collect_profile_form()
        row = self._tuner_selected_model()
        fs_mode = dict(_FS_MODE_MAP).get(self.tuner_fs_mode.get(), "native_messages")
        try:
            dest = t.export_bundle(Path(parent), prof, {"backend": row.backend if row else "unknown", "model": row.key if row else "unknown"}, few_shot_mode=fs_mode)
            self.tuner_last_bundle = dest
            self.tuner_last_delivery = {"kind": "bundle", "bundle_dir": str(dest), "label": f"已导出 {dest.name}", "config_mismatches": [], "regression_label": "未验证"}
            self.tuner_store.save_delivery({
                "id": f"del-{uuid.uuid4().hex[:10]}", "profile_id": prof["id"],
                "run_id": (self.tuner_active_run or {}).get("id"), "created_at": int(time.time()),
                "kind": "bundle", "bundle_dir": str(dest),
            })
            self._tuner_update_delivery_badges()
            self.tuner_status.set(f"已导出配置包：{dest}（未验证，加载目标服务后可执行交付回归）。")
        except Exception as exc:
            self.tuner_status.set(f"导出配置包失败：{exc}")

    def tuner_run_regression(self):
        base = self._tuner_selected_model(self.tuner_model)
        deliv = self._tuner_selected_model(self.tuner_reg_target)
        if not base or not deliv:
            self.tuner_status.set("请选择基座模型和已加载的交付目标模型。")
            return
        prof, _ = self._tuner_collect_profile_form()
        dev_cases = [c for c in self.tuner_cases if (c.get("split") or "dev") == "dev"]
        if not dev_cases:
            self.tuner_status.set("至少需要 1 道开发/回归题。")
            return
        kind = "bundle" if (self.tuner_last_delivery and self.tuner_last_delivery.get("kind") == "bundle") else "ollama"
        bdir = Path(self.tuner_last_delivery["bundle_dir"]) if kind == "bundle" else None
        mismatches = (self.tuner_last_delivery or {}).get("config_mismatches") or []
        judge_row = self._tuner_selected_model(self.tuner_judge_box) if self.tuner_use_judge.get() else None
        self.tuner_cancel.clear()
        self.tuner_progress = queue.SimpleQueue()
        def done(res):
            verdict = res["verdict"]
            if self.tuner_last_delivery is None:
                self.tuner_last_delivery = {
                    "id": f"del-{uuid.uuid4().hex[:10]}", "profile_id": prof["id"],
                    "run_id": (self.tuner_active_run or {}).get("id"), "created_at": int(time.time()),
                    "kind": kind, "label": deliv.target,
                }
            self.tuner_last_delivery["regression_run_id"] = res.get("id")
            self.tuner_last_delivery["regression_label"] = verdict["label"]
            self.tuner_last_delivery["regression_verdict"] = verdict
            self.tuner_store.save_delivery(self.tuner_last_delivery)
            self._tuner_update_delivery_badges()
            self.tuner_status.set(f"交付回归：{verdict['label']} · {'；'.join(verdict.get('reasons') or [])}")
        self.run(lambda: t.run_regression(base, deliv, prof, dev_cases, delivery_kind=kind, bundle_dir=bdir,
                                          config_mismatches=mismatches, judge_row=judge_row, stop=self.tuner_cancel.is_set,
                                          progress=self.tuner_progress.put), done)

    def tuner_export_report(self):
        if not self.tuner_active_run:
            self.tuner_status.set("当前没有可导出的评测报告。")
            return
        report = {
            "run_id": self.tuner_active_run["id"],
            "profile_name": self.tuner_active_run.get("profile_name"),
            "profile_version": self.tuner_active_run.get("profile_version"),
            "purpose": self.tuner_active_run.get("purpose"),
            "status": self.tuner_active_run.get("status"),
            "summary": self.tuner_active_run.get("summary"),
            "delivery": self.tuner_last_delivery,
        }
        path = filedialog.asksaveasfilename(defaultextension=".json", initialfile="ModelDock-tuner-report.json")
        if path:
            Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            self.tuner_status.set("已导出评测汇总报告（默认不含敏感题干与原文）。")
