# ModelDock v0.9 设计文档：能力优化（免训练派生与闭环评测调优）

- **日期**：2026-12-29
- **目标版本**：ModelDock v0.9
- **关联仓库**：`E:\20_PROJECTS\ModelDock`

---

## 1. 意图与背景（Why）

ModelDock v0.2–v0.8 已经覆盖了本地大模型的“运行、显存调度、诊断修复、文件查重共享、离线迁移与通用 Agent 评分”。但在实际使用中，用户下载完一个通用开源模型（如 Qwen、Llama、DeepSeek、Gemma）后，往往会遇到一个核心痛点：**通用模型在细分领域（如 MySQL DBA、代码审查、技术翻译、公文润色、结构化信息抽取）表现不稳定——废话多、格式不统一、术语飘忽或推理参数不合适**。

v0.9 新增「**能力优化**」模块，让用户无需搭建 PyTorch/CUDA 微调环境，就能围绕自己的领域想法，在 ModelDock 内完成 **“起草方案 → 设计测试集 → 原模型 vs 增强版对照评测（支持机器打分 + 人工复核/并行打分） → 迭代修订 → 固化派生为新模型或可复用配置”** 的完整闭环。

---

## 2. 目标、非目标与反目标

### 目标（Goals）
1. **想法快速落地**：用户用自然语言写下领域需求（或选用内置起点模板），即可手动编写或调用本机已加载模型一键起草系统指令、少样本示例（Few-shot）、推荐推理参数及初始领域测试题。
2. **可复现的 A/B 对照评测**：同一套测试题同时评测**基座原模型（基线）**与**增强方案（候选）**，量化展示分数变化与耗时对比，并将每一轮结果版本化存入本机 `history.db`。
3. **混合打分体系**：
   - **确定性规则打分（主引擎）**：必含词、禁含词、正则匹配、合法 JSON 与必填键、最大字数等，快速、零幻觉、可复现；
   - **可选本机模型裁判（LLM-as-a-Judge）**：针对写作、翻译、分析等难以用硬规则衡量的开放场景，按自定义评分要点（Rubric）由本机模型给出 `0–100` 机器分与理由；
   - **人工复核与并行打分**：既支持在机器打分完成后逐题人工复核（认可、修正分数、写批注、标记「增强胜 / 基线胜 / 平局」），也支持无规则或纯开放题下由用户与机器并行打分，界面清晰区分「机器分 / 人工分 / 综合分」。
4. **安全可控的闭环迭代**：支持一键让本机模型分析失败项与人工批注并提出方案修订建议，仅预览、必须经用户明确确认后才应用为新版本。
5. **跨后端固化交付**：
   - **Ollama**：预览确认后通过本机 `POST /api/create` 派生新的本地模型标签（如 `qwen2.5:7b-dba`），其他客户端直接可用；同时支持导出标准 `Modelfile`。
   - **LM Studio / llama.cpp**：导出结构化配置包（`profile.json`、`system_prompt.txt`、`few_shot.json`、`llama-server-args.txt`、`README.txt`）。

### 非目标（Non-Goals）
- 不引入 PyTorch、Transformers、Unsloth 等重型训练依赖，不执行权重级 LoRA/QLoRA 训练。
- 不内置 HTTP 代理服务器拦截外部客户端流量，不实现向量数据库 / 外部文档 RAG 索引。
- 不调用任何公网云端 API（严格保持 `127.0.0.1` 本地回环）。
- 不允许在任何情况下覆盖或修改用户的原始基座模型权重文件。

### 反目标（Anti-Goals）
- **虚假提升**：若增强版仅靠修改评测题或无基线对比就给出“优化成功”，视为设计失败；每次评测必须用同一题集对比基线与候选。
- **静默改写**：未经用户预览与点击确认，绝不自动覆盖用户手工编辑的提示词、参数或已存在的 Ollama 模型标签。
- **破坏便携性与启动速度**：新增模块不得增加第三方 pip 依赖，不得拖慢 ModelDock 启动或破坏 `build.bat` 单文件 PyInstaller 打包。

---

## 3. 技术约束

- **运行时与依赖**：仅使用 Python 3.11–3.15 标准库与现有依赖（`tkinter`/`ttk`、`sqlite3`、`http.client`、`json`、`re`、`pathlib` 等），零新增第三方包。
- **网络隔离**：所有模型推理、起草、裁判、派生请求均通过 `engines.Client` 仅访问 `127.0.0.1` 端口，并沿用 `engines.py` 的远程/云端模型拦截检查（拒绝 `remote_host` / `remote_model` / `cloud` 模型）。
- **线程与状态归属**：沿用 ModelDock 架构约束——**仅 Tk 主线程读写 `self.history.db` 与 UI 变量**；后台推理/评测/派生任务通过 `self.pool`（单线程 `ThreadPoolExecutor`）执行，取消信号通过 `threading.Event`，实时进度通过 `queue.SimpleQueue` 轮询回传。
- **确定性测试**：核心逻辑层（`tuner.py`）完全独立于 Tkinter，单元测试使用本地模拟 HTTP 服务器与临时 SQLite，不下载真实模型。

---

## 4. 方案选型（Approaches）

在规划阶段评估了三条路径，用户已确认选择 **方案 A**：

| 方案 | 核心机制 | 优点 | 局限 | 结论 |
|---|---|---|---|---|
| **A. 免训练派生 + 闭环评测调优** | 系统指令 + Few-shot + 推理参数版本化管理，本地 A/B 对照评测（规则 + 可选本机裁判 + 人工复核），Ollama `/api/create` 直接派生本地标签，LM Studio / llama.cpp 导出配置包 | 保持单文件便携零重型依赖、不挑显卡、秒级迭代、Ollama 派生模型可被所有外部客户端直接使用 | 不修改底层模型权重 | **已选定** |
| **B. A + 外部 LoRA 微调衔接** | 在 A 基础上增加数据集清洗、外部训练配方生成与 LoRA 挂载 | 支持权重级微调 | 强依赖用户另装 CUDA/训练栈且显存门槛高，破坏开箱即用 | 留作未来独立扩展，不纳入 v0.9 |
| **C. 规则优化 + 本机轻量 RAG** | 绑定本地文档/术语库做关键词检索注入 | 适合强依赖私有资料库 | 外部客户端若不走 ModelDock 代理则无法共享增强效果 | 偏离轻量本地模型工作台定位，放弃 |

---

## 5. 架构与模块边界

遵循 ModelDock “后端逻辑 + UI Mixin + 对应单元测试” 的扁平模块化规范：

| 文件 | 职责 | 改动类型 |
|---|---|---|
| `tuner.py` | 数据结构、内置领域模板、本地模型推理封装（Ollama `/api/chat` + OpenAI `/v1/chat/completions`）、一键起草与修订建议、确定性规则评分器、本机裁判评分器、综合分汇总、A/B 对照评测引擎、Ollama `/api/create` 派生、`Modelfile` 与跨后端配置包导出 | **新增** |
| `tuner_ui.py` | `TunerUI` Mixin：提供 `init_tuner()`、`tuner_page()`、4 个子页 UI、SQLite 读写、后台评测进度与取消、人工复核交互、固化预览与确认弹窗 | **新增** |
| `test_tuner.py` | 覆盖规则评分、裁判解析与容错、综合分计算（机器/人工/并行）、A/B 评测与取消、起草/修订解析、`Modelfile` 转义与校验、Ollama 派生安全防线、配置包导出及 `Dock` UI 冒烟测试 | **新增** |
| `app.py` | 注册第 11 个页面（索引 `10`，名称「能力优化」）、混入 `TunerUI`、在 `__init__`/`show`/`run`/`page` 挂载生命周期与进度轮询；版本标识更新至 `0.9` | **小幅修改** |
| `portable.py` | 保持已修复的 Python 3.15 `reserved()` 兼容；版本常量更新至 `0.9`（待发布收尾阶段统一同步 `README.md`、`RELEASE.md`、`.github/workflows/windows.yml`） | **小幅修改** |

> **关键后端适配决策（本设计已定案）**：
> - 当评测目标为 **Ollama** 时，使用原生 `POST /api/chat`（携带 `options: {temperature, top_p, repeat_penalty, num_ctx, num_predict, seed}`），确保评测时生效的 `num_ctx` 与 `repeat_penalty` 与最终 `/api/create` 固化写入的 `PARAMETER` 完全一致。
> - 当评测目标为 **LM Studio / llama.cpp** 时，使用标准 `POST /v1/chat/completions`（携带 `temperature`, `top_p`, `max_tokens`；仅在值非默认时对 `llama.cpp` 附加 `repeat_penalty`，避免不支持扩展字段的后端报 HTTP 400）。
> - **固化参数与评测控制参数分离（工程决策）**：`temperature`、`top_p`、`repeat_penalty`、`num_ctx` 为**模型推理参数**，会写入 Ollama `/api/create`、`Modelfile` 及 `llama-server-args.txt`；`max_tokens`（`num_predict`）与 `seed` 默认仅作为**评测控制参数**，不固化进派生模型（避免锁死外部客户端随机性或强行截断长文输出）。
> - **推理模型思考段处理（工程决策）**：适配 Qwen3 / DeepSeek-R1 等本地推理模型——读取回复时同时兼容 Ollama `message.thinking` 与内联 `<think>...</think>`，将思考内容单独保留在 `thinking` 字段供查看；确定性规则评分、裁判打分以及一键起草/修订 JSON 提取均基于剥离思考段后的最终正文执行，保证三个后端口径一致。
> - Ollama 派生调用 `POST /api/create` 优先使用 Ollama >= 0.5.5 的结构化 JSON 载荷（`{"model", "from", "system", "parameters", "messages", "stream": false}`）；若服务端返回 HTTP 400 且错误信息提示旧版 `modelfile` 字段要求，自动回退一次旧格式 `{"name", "modelfile", "stream": false}`（构建同一份严格转义的 `Modelfile`）。

---

## 6. 数据模型与持久化设计

### 6.1 核心内存数据模型（`tuner.py`）

1. **`Profile`（优化方案）**
   - `id: str`（UUID hex）
   - `name: str`（方案名，如 `"MySQL 8 DBA"`）
   - `version: int`（从 `1` 递增，每次保存/应用修订建议递增）
   - `idea: str`（用户的一句话/一段话领域想法）
   - `template: str`（来源模板标识，如 `"custom"` / `"code"` / `"translate"` / `"extract"` / `"writing"`）
   - `system_prompt: str`
   - `few_shots: list[dict]`（每项 `{"user": str, "assistant": str}`，最多 8 组）
   - `params: dict`：
     - `temperature: float`（范围 `0.0–2.0`，默认 `0.3`）
     - `top_p: float`（范围 `0.05–1.0`，默认 `0.9`）
     - `repeat_penalty: float`（范围 `0.8–2.0`，默认 `1.1`）
     - `num_ctx: int`（范围 `512–131072`，默认 `4096`）
     - `max_tokens: int`（范围 `32–8192`，默认 `512`）
     - `seed: int | None`（默认 `42`，保证可复现）
   - `cases: list[dict]`（领域测试集，见下）
   - `updated_at: int`（Unix 秒）

2. **`TestCase`（单条测试题）**
   - `id: str`（短 UUID）
   - `title: str`（题目标签）
   - `prompt: str`（用户输入）
   - `rules: dict`（可选确定性规则，全空表示纯开放题）：
     - `must_include: list[str]`（统一大小写不敏感匹配，减少表单冗余）
     - `must_exclude: list[str]`（统一大小写不敏感匹配；若需禁止 Markdown 代码围栏，可直接填入 `` ``` ``）
     - `regex: str`（可选正则表达式，保存前校验 `re.compile` 合法性）
     - `json_valid: bool`（校验正文是否为合法 JSON；自动剥离单层首尾 ```` ```json ... ``` ```` 围栏后再解析，若需禁止围栏配合 `must_exclude` 即可）
     - `json_keys: list[str]`（当 `json_valid=True` 时，要求顶层 JSON 对象包含的键）
     - `max_chars: int | None`（最大字符数上限，按剥离思考段后的正文字符数计）
   - `rubric: str`（可选开放评分要点，如 `"术语准确、句式自然、保留原文数字与专有名词"`，供本机裁判和人工复核参考）

3. **`CaseResult`（单题 A/B 评测结果）**
   - `case_id: str`、`title: str`、`prompt: str`
   - `baseline: dict`：`{"text": str, "thinking": str, "seconds": float, "error": str, "rule_score": float | None, "rule_details": list[tuple[str, str, str]], "judge_score": float | None, "judge_reason": str, "machine_score": float | None}`
   - `enhanced: dict`：结构同 `baseline`
   - `human: dict`（人工复核/并行打分，可随时更新并回写 SQLite）：
     - `status: str`（`"pending"` | `"reviewed"`）
     - `baseline_score: float | None`（`0–100`）
     - `enhanced_score: float | None`（`0–100`）
     - `winner: str`（`""` | `"enhanced"` | `"baseline"` | `"tie"`）
     - `note: str`（人工批注，用于后续修订建议输入）

4. **`EvalRun`（一轮完整评测记录）**
   - `id: str`
   - `profile_id: str`、`profile_name: str`、`profile_version: int`
   - `profile_snapshot: dict`（该轮实际评测时的 `system_prompt`、`few_shots`、`params` 快照，保证历史轮次完全可追溯与复现）
   - `backend: str`、`port: int`、`model: str`
   - `judge_enabled: bool`、`judge_backend: str`、`judge_port: int | None`、`judge_model: str`（支持从 `discover()` 跨后端选择任意已加载本地 `llm` 充当裁判；单模型环境下允许自评并在界面提示可能存在自评偏置）
   - `parallel_weight: bool`（独立布尔开关：`False` 表示“机器打分后人工复核分优先”，`True` 表示“机器 50% + 人工 50% 并行加权”；切换后实时重算汇总并写回当前 `tuner_runs` 记录）
   - `created_at: int`
   - `cases: list[CaseResult]`
   - `summary: dict`（由纯函数 `summarize_run(cases, parallel_weight)` 实时重算，保证人工复核与模式切换后汇总分立即同步）：
     - `baseline_machine`, `enhanced_machine`, `delta_machine`（仅对两侧 `machine_score` 均有效的成对题目求均值，保证 `delta = enhanced - baseline` 严格一致）
     - `baseline_human`, `enhanced_human`, `delta_human`（仅对两侧人工分均已填的成对题目求均值）
     - `baseline_final`, `enhanced_final`, `delta_final`（仅对两侧 `final_score` 均有效的成对题目求均值）
     - `reviewed_count`, `total_count`
     - `human_wins`（`{"enhanced": n, "baseline": n, "tie": n}`，严格统计人工显式标记的 `human.winner`）
     - `machine_wins`（`{"enhanced": n, "baseline": n, "tie": n}`，按成对 `machine_score` 统计机器判胜）

### 6.2 打分与汇总规则（明确无歧义）

- **单题规则分（`rule_score`）**：
  - 若该侧推理出错（`error` 非空），跳过规则与裁判打分，`rule_score = judge_score = machine_score = None`。
  - 否则将该题所有非空规则展开为原子检查项（每条必含词、每条禁含词、正则、JSON 合法性、每个必填键、字数上限）；配置 $N \ge 1$ 项且通过 $K$ 项时 `rule_score = round(100 * K / N, 1)`；未配置任何规则时 `rule_score = None`。
- **单题本机裁判分（`judge_score`）**：
  - 仅在 `judge_enabled=True` 且该题存在 `rubric`（或无硬规则）且推理无错误时执行；
  - 裁判请求固定 `temperature=0`，输入剥离思考段后的正文且不暴露“基线/增强”标签，要求仅返回 JSON：`{"score": <0-100 整数>, "reason": "<40字内理由>"}`；
  - 若裁判输出无法解析或分数越界，`judge_score = None`，`judge_reason = "裁判输出格式异常，请人工复核"`（不捏造分数，不中断整轮）。
- **单题机器分（`machine_score`）**：
  - 仅规则分有效 → `rule_score`；仅裁判分有效 → `judge_score`；两者均有效 → `round(0.6 * rule_score + 0.4 * judge_score, 1)`；两者均无 → `None`。
- **单题综合分（`final_score`）与人工复核口径**：
  - 用户点击 **「认可机器分」**：将 `human.baseline_score` / `human.enhanced_score` 填入双方 `machine_score` 并设 `status = "reviewed"`。
  - 用户仅标记 `winner` 或填写 `note` 而不填数字分：同样视为 `status = "reviewed"`（计入 `reviewed_count` 与 `human_wins`），该题 `final_score` 回退取 `machine_score`。
  - 若某侧既有 `machine_score` 又有 `human.*_score`：
    - `parallel_weight=False`（默认，**机器打分后人工复核**）：`final_score = human_score`；
    - `parallel_weight=True`（**机器与人工并行加权**）：`final_score = round(0.5 * machine_score + 0.5 * human_score, 1)`；
  - 若仅存在其中之一，取非空值；两者皆无则为 `None`。

### 6.3 SQLite 表结构（复用 `self.history.db`）

在 `TunerUI.init_tuner()` 中初始化，完全兼容旧库：
```sql
CREATE TABLE IF NOT EXISTS tuner_profiles(
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tuner_runs(
    id TEXT PRIMARY KEY,
    profile_id TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tuner_runs_profile ON tuner_runs(profile_id, created_at DESC);
```
保留每个方案最近 50 轮评测记录（或全局最近 200 轮），防止 `history.db` 无限膨胀。

---

## 7. 关键业务流程与安全防线

### 7.1 内置起点模板（5 套）
降低空白上手门槛，用户可直接选用或作为起草起点：
1. **代码与工程专家**（含确定性代码块/禁闲聊规则 + 示例）
2. **技术文档与专业翻译**（含术语保留规则 + 翻译 Rubric，天然适合机器+人工复核）
3. **结构化 JSON 抽取**（含 `json_valid` + `json_keys` 强校验）
4. **长文写作与公文润色**（含字数上限/禁套话规则 + 文风 Rubric）
5. **空白自定义**

### 7.2 用本机模型一键起草（Draft）与修订建议（Suggest）
- **起草**：将用户的 `idea` + 所选模板方向发给当前选中的已加载本机模型，要求返回严格 JSON（包含 `system_prompt`、`few_shots`、`params`、`cases`）。
  - 解析采用“剥离首尾围栏 → 提取首个平衡 JSON 对象 → 逐字段类型与边界校验（裁剪越界参数、过滤无效正则）”。
  - 起草结果先弹出/展示**预览摘要**（若当前表单非空，提示确认后再填充），绝不静默覆盖用户已有内容。
- **按失败/低分题生成修订建议**：
  - 始终基于**当前方案配置**结合所查看评测轮次的失败硬规则项、低分题（`< 80` 分）、**人工批注（`human.note`）与人工判为基线胜的题**生成修订建议（若正在查看旧轮次，在预览弹窗提示当前参考的是历史轮次 `vX`）；
  - 发送给本机模型，要求仅返回 JSON：`{"diagnosis": str, "system_prompt": str, "few_shots": list, "params": dict}`；
  - 弹窗展示“诊断原因 + 变更前后对比”，用户点击确认后才应用并自动 `version += 1`。

### 7.3 A/B 对照评测执行流
1. **脏状态门禁与前置校验**：若当前方案存在未保存修改，弹窗提示“先保存为新版本再开始评测”（点击确认自动保存并递增 `version`，取消则不启动），确保 `EvalRun` 与已存方案版本严格一致，同时在 `EvalRun.profile_snapshot` 中嵌入本次实际评测快照。校验选中模型（及裁判模型）为已加载的本地 `llm` 实例（非云端、端口未变更），校验测试集非空且所有正则合法。
2. 后台单线程依次对每道题执行：
   - **基线推理**：仅发 `[user_prompt]`，使用固定基线参数（`temperature=0, seed=42, max_tokens=profile.params["max_tokens"]`），不带 `system_prompt` 和 `few_shots`；
   - **增强推理**：发 `[system_prompt] + few_shots + [user_prompt]`，应用方案完整 `params`；
   - **单题容错与服务断连区分（工程决策）**：若遇连接被拒（`ConnectionRefusedError`）或鉴权失败（HTTP 401），直接中止整轮且不保存；若单题发生超时、HTTP 400/422/500 或空响应，将该侧记录 `error`（分数记 `None`）并继续跑完其余题目，避免长跑前功尽弃。
   - **规则评分**：即时计算双方 `rule_score`；
   - **可选裁判评分**：若勾选裁判，依次对基线与增强回复评分（裁判输入不含“谁是增强版”标签，避免位置/名称偏见）。
3. 每步检查 `stop()` 取消事件，并通过 `progress()` 推送当前进度（如 `"第 2/5 题 · 增强推理"`）。取消时明确提示“已停止，本次不保存”。
4. 完成后由 Tk 主线程写入 `tuner_runs`、刷新对比表与历史版本列表，并立即允许用户在右侧复核区逐题人工打分与批注（每次点击保存复核即更新该条 `tuner_runs` JSON）。

### 7.4 固化交付（Materialize）
1. **Ollama 派生本地模型**：
   - 用户填写派生标签名（默认自动建议 `<base_stem>-<slug>:v<version>`，例如 `qwen2.5-7b-mysql-dba:v2`）；
   - 校验：合法 Ollama 模型名字符集；**严禁与基座模型同名**；查询 `/api/tags` 检查是否已存在同名标签（存在时弹窗二次确认是否覆盖）；
   - 预览界面完整显示即将生成的 `Modelfile` 文本（严格转义 `"""` 与换行）；
   - 确认后调用 `POST /api/create` 派生，完成后调用 `/api/tags` 复查新标签已出现，并提示“已在 Ollama 创建 `<new_tag>`，其他客户端可直接使用”。
   - 同时提供「仅导出 Modelfile」按钮，保存到用户选定目录。
2. **LM Studio / llama.cpp 导出配置包**：
   - 用户选择目标目录，新建 `ModelDock-profile-<slug>-v<version>/`（绝不覆盖已有目录），写入：
     - `profile.json`（完整可重新导入 ModelDock 的方案文件）
     - `system_prompt.txt`
     - `few_shot.json`
     - `llama-server-args.txt`（可直接复制的 `--ctx-size`、`--temp`、`--top-p`、`--repeat-penalty` 与系统提示使用说明）
     - `README.txt`（LM Studio Preset / System Prompt 导入步骤）

---

## 8. 界面布局与交互规范

在 `app.py` 左侧导航栏加入「**能力优化**」（建议排在「Agent 测试」之后，索引 `10`，侧边栏顺序 `[9, 8, 6, 1, 7, 4, 10, 0, 2, 3, 5]`）。

页面内部复用现有浅色卡片风格（`white` 卡片 + `teal` 主强调 + `ttk.Notebook`）：
- **顶部公共栏**：基座模型下拉框 +「刷新模型」、方案下拉框 +「新建」「保存」「删除」「导入/导出 JSON」。
- **主区域 4 个 Notebook 标签页**：
  1. **想法与方案**：上方为领域想法输入框 + 模板下拉 +「一键起草」；下方左栏为系统指令多行文本框 + 少样本示例表格（增删改弹窗或行内编辑），右栏为采样/上下文参数表单。
  2. **领域测试集**：左侧为测试题列表（增/删/加载示例题），右侧为单题编辑器（标题、测试提示词、确定性规则字段：必含词/禁含词/正则/JSON 校验/必填键/字数上限，以及开放评分要点 `Rubric`）。
  3. **对照评测与复核**：
     - 顶部控制条：裁判开关 + 裁判模型下拉 +「并行加权」开关 +「开始 A/B 评测」「停止」「生成修订建议」；
     - 汇总指标条：清晰并列显示 `机器分（基线 → 增强 / 差值）`、`人工分`、`综合分`、`已复核进度`；
     - 中部：历史轮次下拉（可回看并继续复核任意历史轮次）+ 逐题结果表（题目、基线机分、增强机分、人工复核、胜出、耗时）；
     - 底部左右分栏：左侧展示选中题目的 **原模型回复 vs 增强版回复 + 规则/裁判明细**；右侧为 **人工复核面板**（基线人工分、增强人工分、快捷按钮「认可机器分」、胜出单选「增强胜/基线胜/平局」、批注输入、「保存本题复核」）。
  4. **固化交付**：
     - 根据当前基座后端高亮对应操作：Ollama 派生标签输入 + `Modelfile` 实时只读预览 +「派生到 Ollama」「导出 Modelfile」；通用「导出 LM Studio / llama.cpp 配置包」。
- **底部状态栏**：左侧状态文案 + 进度提示，右侧「导出当前评测报告 JSON」。

---

## 9. 测试与验证策略

1. **后端单元测试（`test_tuner.py`）**：
   - `TestRulesAndScoring`：覆盖所有确定性规则（含/禁词、正则、JSON 合法与必填键、字数上限）、纯开放题无规则、规则+裁判加权、裁判异常容错、人工复核优先模式 vs 机器/人工并行加权模式。
   - `TestDraftAndSuggest`：模拟本地模型返回干净 JSON、带 Markdown 围栏 JSON、脏字段/越界参数、非法 JSON 报错处理。
   - `TestEvaluationEngine`：起本地 `ThreadingHTTPServer` 模拟 Ollama（`/api/tags`, `/api/ps`, `/api/show`, `/api/chat`）与 LM Studio/llama.cpp（`/v1/chat/completions`），验证基线与增强载荷隔离（基线不带 system/few-shot、增强完整携带）、裁判调用、云端模型拦截、运行中取消。
   - `TestMaterialize`：验证 `Modelfile` 生成与 `"""` 转义、禁止覆盖基座同名、Ollama `/api/create` 现代与旧版回退、LM Studio/llama.cpp 配置包文件完整性与防覆盖保护。
2. **UI 集成测试（`test_tuner.py`）**：
   - 启动 `app.Dock`，切换至 `page(10)`，验证方案保存/重新加载、测试题增删、导入评测记录后执行人工复核并立即更新汇总分、干净关闭（无线程泄漏）。
3. **全量回归与冒烟**：
   - 运行 `py -3 -m unittest -v` 全部通过（含原有 86 项 + 新增 `test_tuner.py`）；
   - 运行 `py -3 app.py --smoke-test` 验证全 11 个页面切换与退出码 `0`。

---

## 10. 留给实现阶段决定的细节（Left to the Builder）

- 5 套内置领域模板的具体中英文提示词与示例题文案。
- Tkinter 子控件的具体像素宽度、网格间距与滚动条排布（遵循现有 `lab_ui.py`、`policy_ui.py`、`library_ui.py` 风格与 `900x620` 最小窗口可用性）。
- 表单辅助函数与 JSON 校验错误提示的细化措辞。
