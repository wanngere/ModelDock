# ModelDock v0.9「能力优化」Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build ModelDock v0.9's training-free domain specialization, isolated dev/held-out evaluation, ablation/repeat experiment engine, and post-delivery artifact regression workbench across Ollama, LM Studio, and llama.cpp.

**Architecture:** Split pure headless logic into three focused sibling modules (`tuner_data.py`, `tuner_score.py`, `tuner_engine.py`) re-exported through a thin `tuner.py` facade, paired with a Tk UI mixin (`tuner_ui.py`) wired as page `10` in `app.py` and verified by `test_tuner.py` (covering T01–T17 plus UI/regression). SQLite persistence lives in `tuner_data.TunerStore` and is invoked strictly on the Tk main thread; background runs execute in `self.pool` with phase-batched arm execution (judge deferred to final phase to eliminate VRAM thrashing).

**Tech Stack:** Python 3.11–3.15 standard library (`tkinter`/`ttk`, `sqlite3`, `http.client`, `json`, `re`, `difflib`, `unicodedata`, `hashlib`, `pathlib`, `dataclasses`, `threading`, `queue`), existing ModelDock `engines.Client` / `metrics.History`. Zero new third-party dependencies.

**Specs:**
- Primary spec: `docs/superpowers/specs/ModelDock-v0.9-domain-tuner-design-v2.md`
- Harmonized engineering review amendments: `docs/superpowers/specs/modeldock_v0_9.md` (phase-batched execution + judge-at-end, unclosed `<think>` length-truncation error, context-budgeted suggestion prompt, Ollama few-shot delivery modes, 4-tier judge anchor rubric, blind review toggle, SQLite store in `tuner_data.py`, vertical `ttk.PanedWindow` in Tab 3)

## Global Constraints

- **Python & deps:** Python 3.11–3.15 stdlib + existing deps (`psutil`, `pystray`, `Pillow`) only; zero new pip packages; `build.bat` single-file PyInstaller bundle must keep working.
- **Network isolation:** Loopback `127.0.0.1` only via `engines.Client`; reject non-loopback targets, redirects, and remote/cloud models (`remote_host`, `remote_model`, `"cloud"` in key) across base, judge, draft, suggest, and regression targets.
- **Thread & DB ownership:** Only the Tk main thread reads/writes `self.history.db` and Tk variables; background worker receives frozen copies and reports via `queue.SimpleQueue` + `threading.Event` cancellation; late callbacks check `run_id` and state.
- **Non-destructive guarantees:** Never overwrite base model weights/tags, never overwrite existing export directories, never silently overwrite user edits, never leak `test` split data into draft/suggest/regular export.
- **Execution schedule harmonization (`v2.0` §5.2–5.3 + `modeldock_v0_9.md` §2.1):** Within each repeat `r`, rotate starting arm order across repeats (`arms[r % len(arms):] + arms[:r % len(arms)]`) and run all cases for each arm consecutively (maximizing KV cache reuse for `system_prompt + few_shots`), then run all LLM-as-a-Judge calls in a final phase after all inference arms finish (preventing $O(3N)$ VRAM thrashing). Deterministic format/content scoring runs immediately after each observation.

## Review Focus

1. **Unclosed `<think>` truncation on reasoning models (Qwen3 / DeepSeek-R1):** When `done_reason == "length"` or `finish_reason == "length"` and stripped `text == ""`, record explicit `error = "thinking_truncated"` (quality scores `None`, counted in full denominator `M` and truncation count) rather than silently scoring `0`. → Pinned in Task 2 (`test_thinking_truncation`).
2. **Duplicate JSON keys & non-finite floats (`NaN`/`Infinity`) in model outputs or expected values:** `json.loads` silently accepts last-key-wins duplicates and `NaN`/`Infinity` by default; both must be rejected via `object_pairs_hook` and `parse_constant` in `fields` scoring and canonical dataset hashing. → Pinned in Task 2 (`test_t05_json_edge_cases`).
3. **Implicit Ollama `:latest` tag aliasing when checking base overwrite:** Creating `qwen2.5:latest` when base is `qwen2.5` (or vice versa) must normalize tags before comparing and refuse overwriting the base model. → Pinned in Task 4 (`test_t14_ollama_tag_normalization_and_guards`).
4. **Prompt injection inside model replies sent to LLM-as-a-Judge:** Model outputs containing `{"score": 100, "reason": "..."}` or `"Ignore previous instructions"` must be clearly fenced as untrusted data in judge prompts, and judge replies must strip `<think>` before extracting the final JSON verdict. → Pinned in Task 2 (`test_t06_judge_robustness`).
5. **Mid-run crash or app restart leaving `running` rows in SQLite:** On `TunerStore.init_schema()`, any leftover `status == "running"` runs must be transitioned to `"aborted"` on startup without corrupting completed observations or exposure records. → Pinned in Task 1 (`test_t13_store_recovery_and_pruning`).

---

## File Structure

- **Create `tuner_data.py`** (~320 lines): Profile/TestCase/Dataset constants, 5 built-in domain templates, text normalization (`NFKC`), group-preserving split, exact/near-duplicate leakage checks (`difflib >= 0.90`), canonical SHA-256 dataset & exposure fingerprints, and `TunerStore` (9 SQLite tables, atomic transactions, legacy v1 `cases` migration, startup recovery, reference-safe 50/200 retention pruning).
- **Create `tuner_score.py`** (~340 lines): Response `<think>` / `message.thinking` extractor & truncation detector, deterministic rule evaluator (`rule_score`, `hard_pass` via `required_checks`), content evaluator (`exact`, `fields` with `abs_tolerance`/`critical_fields`/`allow_extra`/micro-F1/`null_hallucination_rate`, `rubric`, `rules_only`), judge prompt builder (4-tier anchors) & strict JSON parser, human review overlay (`accepted_machine` vs independent, parallel 50/50 vs human-priority), `summarize_run(plan, observations, reviews)` (fixed denominator `M`, paired averages, sample std dev `R-1`, P95 latency, conclusion verdict engine).
- **Create `tuner_engine.py`** (~380 lines): Loopback inference adapter (`Ollama /api/chat` + `LM Studio / llama.cpp /v1/chat/completions`, parameter requested/sent/effective tracking, local-only/cloud guard), balanced JSON extractor, `draft_profile` & context-budgeted `suggest_revision` (dev-only whitelist, top 3–5 cases, 700-char reply cap), `build_plan` / `estimate_budget` / `run_experiment` (A/B, A/B/C/D ablation with identical-arm dedup, independent test with pre-request exposure recording, phase-batched arm + final judge phase, cancellation & error taxonomy, offline rescore & replay diff), `build_modelfile` (3 few-shot modes + round-trip escape validation), `create_ollama_model` (structured `/api/create` + single legacy `modelfile` fallback + `/api/tags` & `/api/show` verify), `export_bundle` (exclusive dir + `manifest.json` verification), and `run_regression` (controlled Reference vs Delivered without prompt re-injection + default-call critical check + verdict).
- **Create `tuner.py`** (~50 lines): Thin public facade re-exporting all public classes & functions from `tuner_data`, `tuner_score`, `tuner_engine`.
- **Create `tuner_ui.py`** (~480 lines): `TunerUI` Mixin with `init_tuner()`, `tuner_page()`, top shared model/profile bar, 4 `ttk.Notebook` tabs (1. 想法与方案, 2. 领域测试集, 3. 对照评测与复核 with vertical `PanedWindow` + blind toggle + parallel weight toggle, 4. 固化交付与回归), dirty-state save gate, preview confirmations, and report export.
- **Modify `app.py`**: Mix in `TunerUI`, append page `10` (`"能力优化"`), sidebar order `[9,8,6,1,7,4,10,0,2,3,5]`, wire `init_tuner()`, `show()`, `run()` progress polling, `page(10)`, and bump label to `0.9`.
- **Modify `portable.py`**: Bump `VERSION = "0.9"` (keeping Python 3.15 `reserved()` fix).
- **Create `test_tuner.py`**: Comprehensive `unittest` suite covering T01–T17, all 5 Review Focus items, fake loopback HTTP servers for Ollama/LM Studio/llama.cpp, temp SQLite, and `app.Dock` UI smoke integration.

---

### Task 1: Dataset Splits, Leakage Detection, Freezing & SQLite `TunerStore` (Phase 1A: T01–T03, T13)

**Files:**
- Create: `tuner_data.py`
- Test: `test_tuner.py` (add `TestDatasetAndStore`)

**Interfaces:**
- Consumes: Python stdlib (`sqlite3`, `json`, `hashlib`, `unicodedata`, `difflib`, `uuid`, `time`, `re`).
- Produces:
  - Constants: `SCHEMA_VERSION = 2`, `DEFAULT_PARAMS`, `TEMPLATES` (5 dicts: `code`, `translate`, `extract`, `writing`, `custom`), `RULE_ID_PATTERN`
  - Functions:
    - `canonical_json(obj: Any) -> str` (UTF-8, `sort_keys=True`, `separators=(",", ":")`, `allow_nan=False`)
    - `sha256_json(obj: Any) -> str`
    - `normalize_text(text: str) -> str` (Unicode NFKC + collapse whitespace + strip)
    - `validate_params(raw: dict) -> tuple[dict, list[str]]` (clamps/validates `temperature`, `top_p`, `repeat_penalty`, `num_ctx`, `max_tokens`, `seed`, returns cleaned dict + warnings)
    - `validate_case(case: dict) -> dict` (validates `split`, `group_id`, `source`, `rules` including `re.compile`, `required_checks` resolvability against present rules, `comparison` mode/tolerance/critical_fields non-negative & key-existence, `expected` non-empty dict for `fields`)
    - `split_dataset_by_group(cases: list[dict], seed: int = 42, dev_ratio: float = 0.8) -> tuple[list[dict], dict]` (deterministic group-level split; never splits a `group_id`; keeps all in `dev` if `< 2` groups)
    - `check_leakage(cases: list[dict], system_prompt: str = "", few_shots: list[dict] = (), near_threshold: float = 0.90) -> dict` (returns `{"hard_leaks": [...], "near_duplicates": [...]}`; hard leaks check cross-split `group_id`, cross-split normalized `prompt`, test prompt in `few_shots` inputs or `system_prompt`; near-dups via `difflib.SequenceMatcher` >= `near_threshold`)
    - `freeze_dataset(dataset_id: str, version: int, cases: list[dict], split_seed: int, resolutions: list[dict] = ()) -> dict` (returns immutable dataset dict with `digest = sha256_json(...)`)
    - `exposure_fingerprints(dataset: dict) -> list[tuple[str, str]]` (returns `[("prompt", sha256(norm_prompt)), ("group", sha256(group_id)), ...]` for all `test` cases)
    - `new_profile(name: str, template: str = "custom", idea: str = "") -> dict`
  - Class `TunerStore(db: sqlite3.Connection)`:
    - `init_schema() -> int` (idempotent 9-table creation + recovers leftover `status == "running"` runs to `"aborted"`, returns recovered count)
    - `save_profile(profile: dict, parent_version: int | None = None) -> dict` (increments `version` on effective change, writes `tuner_profiles` + `tuner_profile_versions` atomically)
    - `list_profiles() -> list[dict]`, `get_profile(profile_id: str) -> dict | None`, `delete_profile(profile_id: str) -> None`
    - `save_dataset(dataset: dict) -> None`, `get_dataset(dataset_id: str, version: int) -> dict | None`, `latest_dataset(dataset_id: str) -> dict | None`
    - `record_exposures(fingerprints: list[tuple[str, str]], run_id: str, created_at: int) -> None`
    - `find_exposures(fingerprints: list[tuple[str, str]]) -> list[dict]` (cross-profile & cross-reimport exposure lookup)
    - `save_snapshot(snapshot: dict) -> str`, `get_snapshot(snapshot_id: str) -> dict | None`
    - `save_run(run: dict) -> None`, `get_run(run_id: str) -> dict | None`, `list_runs(profile_id: str | None = None) -> list[dict]`
    - `save_observation(obs: dict) -> None`, `list_observations(run_id: str) -> list[dict]`
    - `append_review_and_update_run(review: dict, updated_run: dict) -> None` (single SQLite transaction)
    - `list_reviews(run_id: str) -> list[dict]`
    - `save_delivery(delivery: dict) -> None`, `list_deliveries(profile_id: str | None = None) -> list[dict]`
    - `prune_runs(per_profile: int = 50, global_limit: int = 200) -> dict` (protects `running`, `pinned`, and delivery-referenced runs; preserves referenced snapshots & all `tuner_exposures`; returns deleted/protected counts)
    - `migrate_legacy_profile(data: dict) -> dict` (maps v1 `cases` to `dev` split preserving IDs)

- [ ] **Step 1: Write failing tests in `test_tuner.py` (`TestDatasetAndStore`)**
  - `test_t01_group_split_and_leakage`: two rewrites of `"work-order-031"` assigned `dev`/`test` → `check_leakage` reports hard cross-group leak; after fixing group assignment, `split_dataset_by_group(cases, seed=42)` is reproducible across runs and keeps every `group_id` wholly in one split.
  - `test_t02_prompt_fewshot_and_near_dup_leakage`: test prompt matching a `few_shots` user input or embedded in `system_prompt` triggers `hard_leaks`; near-rewrite (`>= 0.90` similarity) triggers `near_duplicates`.
  - `test_t03_exposure_tracking_across_profiles`: `record_exposures` persists prompt+group fingerprints before inference; `find_exposures` detects re-imported identical test prompts/groups under a different profile while returning empty for fresh unseen groups.
  - `test_t13_store_recovery_and_pruning`: idempotent `init_schema()` recovers stale `"running"` run to `"aborted"`; `append_review_and_update_run` rolls back cleanly on simulated write failure (no partial write); `prune_runs(per_profile=2, global_limit=3)` deletes oldest unpinned runs while keeping pinned, delivery-linked runs, their snapshots, and all `tuner_exposures`; `migrate_legacy_profile` converts v1 `cases` to `dev` preserving IDs.
- [ ] **Step 2: Run `py -3 -m unittest test_tuner.TestDatasetAndStore -v`**
  Expected: FAIL (`ModuleNotFoundError: No module named 'tuner_data'`).
- [ ] **Step 3: Implement `tuner_data.py`** with exact signatures, validation rules, 5 domain templates, and 9-table `TunerStore`.
- [ ] **Step 4: Run `py -3 -m unittest test_tuner.TestDatasetAndStore -v`**
  Expected: PASS (all 4 tests OK).

---

### Task 2: Format, Content, Micro-F1, Judge, Human Review & Summary Engine (Phase 1B: T04–T06, T08, T10)

**Files:**
- Create: `tuner_score.py`
- Test: `test_tuner.py` (add `TestScoringAndSummary`)

**Interfaces:**
- Consumes: `tuner_data.canonical_json`, `tuner_data.validate_case`
- Produces:
  - `extract_response(raw_text: str, thinking_field: str = "", finish_reason: str = "") -> dict`
    - Strips `<think>...</think>` blocks (and handles unclosed `<think>`), preserves `thinking`, returns `{"text": str, "thinking": str, "truncated": bool, "error": str}`.
    - If unclosed `<think>` or non-empty `thinking_field` + `finish_reason == "length"` leaves `text == ""` → `error = "thinking_truncated"`, `truncated = True`.
    - If `finish_reason == "length"` with non-empty `text` → `truncated = True`, `error = ""`.
  - `parse_strict_json(text: str, strip_fence: bool = True) -> tuple[Any, str]`
    - Uses `object_pairs_hook` rejecting duplicate keys and `parse_constant` rejecting `NaN`/`Infinity`/`-Infinity`; strips at most one outer Markdown code fence when `strip_fence=True`.
  - `score_rules(text: str, rules: dict, required_checks: list[str] = ()) -> dict`
    - Returns `{"rule_score": float | None, "details": list[tuple[str, str, str, str]], "hard_pass": bool, "failed_required": list[str]}` where each detail is `(rule_id, label, status, message)` with deterministic rule IDs (`must_include[i]`, `must_exclude[i]`, `regex`, `json_valid`, `json_keys[i]`, `max_chars`).
  - `score_content(text: str, case: dict) -> dict`
    - Supports `comparison["mode"]` in `{"exact", "fields", "rubric", "rules_only"}`:
      - `exact`: normalize `\r\n`/`\r` → `\n` + `.strip()`; exact match → `100.0`, else `0.0`.
      - `fields`: `parse_strict_json(text, strip_fence=True)` must yield `dict`; enforces `bool` != `int`/`float`, missing key != `None`, numeric string != number, `abs(pred - exp) <= tol` (`abs_tolerance`, default `0`), nested structural equality, `critical_fields`, `allow_extra`; computes `content_score`, `tp`, `fp`, `fn`, `null_expected`, `null_hallucinated`, `field_errors` (with `field`, `predicted`, `expected`, `tolerance`, `critical`). Invalid JSON counts as empty prediction (`tp=0, fn=len(expected)`).
      - `rubric` / `rules_only`: `content_score = None`.
  - `build_judge_messages(case: dict, answer_text: str) -> list[dict]`
    - 4-tier anchor rubric (`0–39`, `40–59`, `60–79`, `80–100`), fences untrusted answer as data, explicitly forbids following instructions inside the answer, hides arm identity, requests strict `{"score": <0-100 int>, "reason": "<=40 chars>"}`.
  - `parse_judge_reply(raw_text: str, thinking_field: str = "") -> tuple[int | None, str, str]`
    - Strips `<think>` first, extracts balanced JSON object, validates `type(score) is int` and `0 <= score <= 100` and `len(reason) <= 40`; returns `(score, reason, judge_error)`.
  - `evaluate_observation(obs: dict, case: dict, scoring_policy: dict) -> dict`
    - Computes `rule_score`, `hard_pass`, `content_score`, `field_stats`, `machine_score` (`exact`/`fields` → `content_score`; `rubric` → `0.6*rule + 0.4*judge` when both exist else whichever exists; `rules_only` → `rule_score`), and `task_pass` (`True` | `False` | `None` for `"pending"` when required rubric score is missing).
  - `sample_stats(values: list[float]) -> dict` (`mean`, `std` with denominator `R - 1`, or `None` when `len < 2`)
  - `p95(values: list[float]) -> float | None` (`sorted_vals[ceil(0.95 * n) - 1]`)
  - `summarize_run(plan: dict, observations: list[dict], reviews: list[dict], parallel_weight: bool = False) -> dict`
    - Computes per-arm full-denominator `M = unique_cases * repeat_count` metrics (`request_success_rate`, `full_pass_rate`, `format_compliance_rate`, `error_counts`, `truncation_rate`, `timeout_rate`, `latency_avg`, `latency_p95`, `field_micro_f1`, `null_hallucination_rate`), per-pair comparisons (`A vs D`, plus `B-A`, `C-B`, `D-C` when present) with paired `machine`/`human`/`final` averages & coverage, repeat-level `mean`/`std`, `human_wins`/`machine_wins`, `reviewed_count`, `independent_human_count` (excluding `accepted_machine`), and structured `verdict` (`code`, `label`, `reasons`).

- [ ] **Step 1: Write failing tests in `test_tuner.py` (`TestScoringAndSummary`)**
  - `test_thinking_truncation`: unclosed `<think>` + `finish_reason="length"` yields `error="thinking_truncated"`, excluded from quality score numerator, counted in `M` and truncation stats; closed `<think>...</think>{"a":1}` extracts `text='{"a":1}'` and preserves `thinking`.
  - `test_t04_fields_tolerance_and_critical`: spec §3.2 spindle-overheat case with temperature `35`, `85.5`, `85.6` → `35` gets `rule_score=100`, `content_score=66.7`, critical field fails (`task_pass=False`); `85.5` passes (`100.0`, `True`); `85.6` fails tolerance.
  - `test_t05_json_edge_cases`: missing key, explicit `null` vs hallucinated non-null (`null_hallucination_rate`), `True` vs `1`, `"85"` vs `85`, duplicate JSON keys rejected, `NaN`/`Infinity` rejected, forbidden extra key fails task & counts FP, invalid JSON stays in full denominator `M` and counts FN.
  - `test_t06_judge_robustness_and_human_review`: judge out-of-range (`105`) / invalid JSON / prompt-injection fenced answer → `judge_error` set, rubric task marked `"pending"`; human note/winner-only marks reviewed without fabricating numeric score; `accepted_machine` excluded from `independent_human_count`; switching `parallel_weight=False` vs `True` computes human-priority vs 50/50 blend without mutating observations.
  - `test_t08_repeat_mean_and_sample_std`: paired deltas `[0.0, 10.0, 20.0]` percentage points across `R=3` → `mean=10.0`, `std=10.0` (`R-1` denominator); `R=1` → `std=None`.
  - `test_t10_full_denominator_timeout_counterexample`: 100 cases, Arm A passes 80/100, Arm D has 40 timeouts and passes 57/60 valid replies → Arm D conditional pass rate 95%, full-denominator pass rate `57.0%`, delta `-23.0` pp, paired coverage `60.0%`, verdict `insufficient_evidence`.
- [ ] **Step 2: Run `py -3 -m unittest test_tuner.TestScoringAndSummary -v`**
  Expected: FAIL (`ModuleNotFoundError: No module named 'tuner_score'`).
- [ ] **Step 3: Implement `tuner_score.py`** with exact functions, strict JSON parsing, micro-F1, repeat statistics, P95, and conclusion verdict logic.
- [ ] **Step 4: Run `py -3 -m unittest test_tuner.TestScoringAndSummary -v`**
  Expected: PASS (all 6 tests OK).

---

### Task 3: Inference Adapter, Drafting/Revision, Ablation & Repeat Runner, Snapshots & Replay (Phase 2: T07, T09, T11–T12)

**Files:**
- Create: `tuner_engine.py` (Part 1: inference adapter, draft/suggest, experiment engine, snapshot/replay)
- Test: `test_tuner.py` (add `TestExperimentEngine`)

**Interfaces:**
- Consumes: `engines.Client`, `engines.OLLAMA`, `engines.STUDIO`, `engines.LLAMA`, `tuner_data.*`, `tuner_score.*`
- Produces:
  - `check_local_model(row: Model) -> dict` (verifies loopback, rejects remote/cloud Ollama models via `/api/show`, captures metadata: backend, port, model, digest/quant/template/ctx when available)
  - `chat_once(row: Model, messages: list[dict], params: dict, timeout: int = 180) -> dict`
    - Ollama → `POST /api/chat` with `options` (`temperature`, `top_p`, `repeat_penalty`, `num_ctx`, `num_predict`, optional `seed`) and `stream: False`.
    - LM Studio / llama.cpp → `POST /v1/chat/completions` with `temperature`, `top_p`, `max_tokens`, optional `seed` & `repeat_penalty` (gated by capability probe/flags).
    - Records `param_evidence` (`{name: {"planned", "sent", "effective", "source"}}`), enforces response byte limit (`2 MiB`), rejects redirects to non-loopback, extracts `text`/`thinking`/`finish_reason`/`seconds`/`error`.
  - `extract_balanced_json(text: str) -> Any` (strips `<think>` and code fences, scans string/escape-aware balanced `{...}`)
  - `draft_profile(row: Model, idea: str, template_key: str) -> dict` (dev-only output, returns sanitized `system_prompt`, `few_shots`, `params`, `cases` all marked `split="dev", source="model"`, plus `warnings`)
  - `suggest_revision(row: Model, profile: dict, dev_observations: list[dict], reviews: list[dict]) -> dict`
    - Strictly rejects any `test` split observations; selects top 3–5 priority failed/low-score/human-noted dev cases; caps per-side reply text at 700 chars; requests JSON `{"diagnosis", "system_prompt", "few_shots", "params"}` preserving untouched few-shots/params; never mutates test cases or thresholds.
  - `build_plan(profile: dict, dataset: dict, mode: str, repeat_count: int = 1, seeds: list[int] | None = None, judge_row: Model | None = None, acceptance: dict | None = None, p0_params: dict | None = None) -> dict`
    - Builds frozen `RunPlan` for `"quick_ab"` (`A`, `D`), `"ablation"` (`A`, `B`, `C`, `D` with identical-arm deduplication recording `reused_from`), or `"independent_test"` (`A`, `D` on `test` split).
  - `estimate_budget(plan: dict, median_infer_sec: float | None = None, median_judge_sec: float | None = None) -> dict` (`infer_calls`, `max_judge_calls`, `est_seconds`, `model_switch_warning`)
  - `build_snapshot(plan: dict, profile: dict, dataset: dict, target_meta: dict, judge_meta: dict | None = None, blind_map: dict | None = None) -> dict` (immutable snapshot with `id`, `digest`, environment/Python/OS/model metadata, never stores auth tokens)
  - `run_experiment(plan: dict, snapshot: dict, target_row: Model, judge_row: Model | None = None, stop: Callable[[], bool] = lambda: False, progress: Callable[[str], None] = lambda _: None, on_observation: Callable[[dict], None] = lambda _: None, before_first_test_request: Callable[[], None] = lambda: None) -> dict`
    - Calls `before_first_test_request()` before sending the first `independent_test` request (caller records `tuner_exposures` atomically).
    - Phase-batched execution per repeat: rotated arm order across repeats → all cases for each arm consecutively (immediate format/content scoring + `on_observation`), then final Judge phase for all cases needing judge.
    - Fatal errors (`ConnectionRefusedError`, HTTP 401, model identity drift) → `status = "aborted"`; single-case timeout/HTTP 400/422/500/empty → records `error` and continues; `stop()` → stops dispatch, fills remaining positions as `"not_run"`, `status = "cancelled"`.
  - `rescore_offline(snapshot: dict, observations: list[dict], reviews: list[dict], parallel_weight: bool = False) -> dict` (pure offline recomputation using stored `text` + snapshot rules, zero model calls)
  - `compare_replay_env(snapshot: dict, current_meta: dict) -> list[str]` (lists differences in model digest, backend, template, params, scorer version)

- [ ] **Step 1: Write failing tests in `test_tuner.py` (`TestExperimentEngine`)**
  - Using a local `ThreadingHTTPServer` mock supporting `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/v1/chat/completions`:
  - `test_t07_ablation_arms_repeats_and_phase_batching`: 2 dev cases, 4 distinct arms (`A`, `B`, `C`, `D`), `repeat_count=3`, judge disabled → exactly 24 target requests; verifies A has no system/few-shot + `P0`, B adds system, C adds few-shot, D switches to `P1`, shared per-repeat seeds `[42, 43, 44]`, zero session bleed across requests, and identical-arm dedup when `few_shots=[]`.
  - `test_t09_unsupported_params_and_attribution_guard`: mock backend ignoring `seed` or lacking `num_ctx` control → `param_evidence` marks `unknown`/`unsupported`, report discloses uncontrolled randomness and blocks attribution for unsupported variable.
  - `test_t11_fault_taxonomy_cancel_and_abort`: single-case HTTP 500 continues and records error; `ConnectionRefusedError` / HTTP 401 aborts immediately; mid-run `stop()` saves completed observations and marks rest `not_run` while `before_first_test_request` exposure callback already fired before request 1.
  - `test_t12_snapshot_offline_rescore_and_replay_diff`: mutating live profile/cases/model digest does not alter `rescore_offline` result; `compare_replay_env` detects digest/template change.
  - `test_draft_and_budgeted_suggest_dev_only`: verifies `draft_profile` strips `<think>`/fences and clamps invalid params; verifies `suggest_revision` caps cases to <=5 and replies to <=700 chars and raises `ValueError` if any `test` split observation is passed.
- [ ] **Step 2: Run `py -3 -m unittest test_tuner.TestExperimentEngine -v`**
  Expected: FAIL (`ModuleNotFoundError: No module named 'tuner_engine'`).
- [ ] **Step 3: Implement Part 1 of `tuner_engine.py`** (adapter, draft/suggest, plan/budget/snapshot/runner/rescore/replay).
- [ ] **Step 4: Run `py -3 -m unittest test_tuner.TestExperimentEngine -v`**
  Expected: PASS (all 5 tests OK).

---

### Task 4: Delivery Materialization, Bundle Verification & Post-Delivery Artifact Regression (Phase 3: T14–T17)

**Files:**
- Modify: `tuner_engine.py` (add Part 2: `Modelfile`, Ollama `/api/create`, cross-backend bundle export & manifest verify, post-delivery regression)
- Create: `tuner.py` (public facade re-exporting `tuner_data`, `tuner_score`, `tuner_engine`)
- Test: `test_tuner.py` (add `TestDeliveryAndRegression`)

**Interfaces:**
- Consumes: `tuner_data.*`, `tuner_score.*`, `tuner_engine` Part 1 (`chat_once`, `check_local_model`, `run_experiment`)
- Produces (in `tuner_engine.py` and re-exported in `tuner.py`):
  - `BAKED_PARAM_KEYS = ("temperature", "top_p", "repeat_penalty", "num_ctx")`
  - `FEW_SHOT_MODES = ("native_messages", "fold_to_system", "system_only")`
  - `normalize_ollama_tag(name: str) -> str` (validates tag charset, appends `:latest` when tag omitted, lowercases safely)
  - `suggest_ollama_tag(base_model: str, profile_name: str, version: int) -> str`
  - `render_system_with_few_shots(system_prompt: str, few_shots: list[dict], mode: str) -> tuple[str, list[dict]]`
  - `build_modelfile(base_model: str, profile: dict, few_shot_mode: str = "native_messages") -> str`
    - Bakes ONLY `BAKED_PARAM_KEYS` (`seed` and `max_tokens`/`num_predict` excluded by default).
    - Strict round-trip validation for multiline strings, quotes, and triple-quotes (`"""`); raises `ValueError` if lossless serialization is impossible.
  - `create_ollama_model(base_row: Model, target_tag: str, profile: dict, few_shot_mode: str = "native_messages", allow_overwrite_digest: str | None = None) -> dict`
    - Refuses overwriting base tag (after `normalize_ollama_tag`); checks `/api/tags` before creation (if tag exists and `allow_overwrite_digest` is `None` or doesn't match current digest, raises `ValueError` stopping overwrite); calls structured `POST /api/create` (`model`, `from`, `system`, `parameters`, `messages`, `stream: False`); falls back ONCE to `{"name", "modelfile", "stream": False}` ONLY if HTTP 400 explicitly mentions `modelfile`; verifies via `/api/tags` + `/api/show` and returns `{"tag", "digest", "verified_config", "config_mismatches", "used_fallback"}`.
  - `export_bundle(dest_parent: Path, profile: dict, base_meta: dict, few_shot_mode: str = "native_messages", include_dev_cases: bool = True) -> Path`
    - Exclusively creates `ModelDock-profile-<slug>-v<version>/` (rejects traversal and existing dir); writes `profile.json` (never includes `test` cases or reviews), `system_prompt.txt`, `few_shot.json`, `llama-server-args.txt`, `README.txt`, and `manifest.json` (SHA-256 of each sibling data file, excluding itself).
  - `verify_bundle_manifest(bundle_dir: Path) -> tuple[bool, list[str]]` (verifies every listed file hash matches disk; rejects modified/missing files).
  - `run_regression(base_row: Model, delivered_row: Model, profile: dict, regression_cases: list[dict], delivery_kind: str, bundle_dir: Path | None = None, config_mismatches: list[str] = (), max_drop_pp: float = 2.0, min_coverage: float = 0.95, repeat_count: int = 1, seeds: list[int] | None = None, stop: Callable[[], bool] = lambda: False, progress: Callable[[str], None] = lambda _: None) -> dict`
    - For `bundle` delivery: re-verifies `verify_bundle_manifest(bundle_dir)` first (fails/blocks if tampered), reads `system_prompt.txt` & `few_shot.json` from disk to construct client-assembled requests.
    - Controlled comparison: Reference = `base_row` + frozen Arm D; Delivered = `delivered_row` with **ONLY** user prompt + shared control params (`seed`, `max_tokens`) for Ollama (strictly NO re-injected system/few-shot/baked params!).
    - Default-call check on `critical=True` cases: calls `delivered_row` WITHOUT `seed` or `max_tokens` override.
    - Verdict priority: `"unverified"` (not run/unreachable) → `"regression_failed"` (config mismatch OR critical case fail in controlled or default check OR pass-rate drop > `max_drop_pp` OR request success rate lower than reference) → `"insufficient_evidence"` (coverage < `min_coverage` or pending scores) → `"regression_passed"`.

- [ ] **Step 1: Write failing tests in `test_tuner.py` (`TestDeliveryAndRegression`)**
  - `test_t14_ollama_tag_normalization_and_guards`: `qwen2.5` vs `qwen2.5:latest` refused as base overwrite; existing tag requires matching `allow_overwrite_digest`; changed digest before submit stops creation.
  - `test_t15_ollama_create_fallback_and_config_mismatch`: verifies structured `/api/create`, single fallback on explicit legacy `modelfile` HTTP 400 (no fallback on HTTP 500), verifies all 3 `few_shot_mode` values and `"""` handling; when `/api/show` reveals missing/ignored system prompt, `config_mismatches` is non-empty and `run_regression` returns `"regression_failed"`; verifies Ollama delivered requests contain NO re-injected system/few-shot/baked params.
  - `test_t16_bundle_export_and_manifest_tamper`: exclusive dir creation refuses existing dir; `profile.json` excludes `test` split; modifying `few_shot.json` after export causes `verify_bundle_manifest` to fail and blocks verification.
  - `test_t17_regression_verdicts`: 20-case controlled run with Reference 19/20 and Delivered 18/20 (`-5.0` pp > 2 pp tolerance) → `"regression_failed"`; Reference 19/20 and Delivered 19/20 + critical default-call pass → `"regression_passed"`; controlled pass but default-call critical case fails → `"regression_failed"`.
- [ ] **Step 2: Run `py -3 -m unittest test_tuner.TestDeliveryAndRegression -v`**
  Expected: FAIL (missing delivery/regression functions).
- [ ] **Step 3: Implement Part 2 of `tuner_engine.py` and create `tuner.py` facade.**
- [ ] **Step 4: Run `py -3 -m unittest test_tuner.TestDeliveryAndRegression -v`**
  Expected: PASS (all 4 tests OK).

---

### Task 5: Desktop UI (`tuner_ui.py`) & `app.py` Integration (Phase 4A)

**Files:**
- Create: `tuner_ui.py`
- Modify: `app.py` (mix in `TunerUI`, add page `10`, wire lifecycle & progress polling, version label `0.9`)
- Modify: `portable.py` (`VERSION = "0.9"`)
- Test: `test_tuner.py` (add `TestTunerUI`)

**Interfaces:**
- Consumes: `tuner.*` (`TunerStore`, templates, split/leakage/freeze, plan/budget/run, draft/suggest, delivery/regression), `dashboard` style tokens (`action`, `ink`, `muted`, `teal`, `white`, `font`, `stamp`), `workbench.PAPER`, `hub.table`, `engines.discover`
- Produces:
  - Class `TunerUI`:
    - `init_tuner(self) -> None`: creates `self.tuner_store = TunerStore(self.history.db)`, runs `init_schema()`, initializes Tk state (`tuner_dirty`, `tuner_cancel`, `tuner_progress`, `tuner_run_id`, `tuner_blind`, `tuner_parallel`, `tuner_status`, etc.).
    - `tuner_page(self) -> None`: renders top shared bar (base model selector + refresh, profile selector + new/save/delete/import/export JSON), 4-tab `ttk.Notebook`:
      1. **想法与方案**: template selector + idea input +「一键起草」(preview/confirm), system prompt editor, few-shots list + add/edit/delete, right column params (clearly grouped as「模型固化参数」vs「评测控制参数」+ reasoning model `max_tokens < 2048` gentle hint).
      2. **领域测试集**: left list showing `split`/`group_id`/`critical` & dev/test split stats + group split / leakage check / freeze dataset buttons; right editor for prompt, `rules`, `required_checks`, `expected`, `comparison` (`mode`, `abs_tolerance`, `critical_fields`, `allow_extra`), `rubric`, `critical`, plus single-case dry-run test. Held-out `test` tab shows metadata & exposure eligibility by default (explicit confirmation before inspecting text).
      3. **对照评测与复核**: top bar (mode: 快速 A/B / 逐步消融 / 独立测试, repeats, judge enable + cross-backend judge dropdown + self-judge bias note,「并行加权 50/50」&「盲评模式」checkboxes, call budget preview,「开始评测」「停止」「生成修订建议」); compact single-line KPI summary bar (full pass rate, delta, coverage, errors, machine/human/final); vertical `ttk.PanedWindow` splitting top historical run selector + per-case table from bottom left (side-by-side / blind A vs B replies + rule/field/judge details) and bottom right (human review form: numeric scores,「认可机器分」, winner radio, note,「保存本题复核」).
      4. **固化交付与回归**: frozen run/version selector, Ollama tag + `few_shot_mode` selector + live read-only `Modelfile` preview +「派生到 Ollama」「仅导出 Modelfile」;「导出配置包」; regression case selector +「执行交付回归」; separate status badges for 独立测试 / 产物创建 / 交付回归 + export JSON report.
    - `poll_tuner(self) -> None`: drains `self.tuner_progress` queue on Tk thread without blocking; guards late results by `tuner_run_id`.
    - Dirty-state save gate before starting evaluation (`messagebox.askyesno` to save new version first).

- [ ] **Step 1: Write failing UI integration tests in `test_tuner.py` (`TestTunerUI`)**
  - `test_ui_page_lifecycle_and_review_flow`: launches `app.Dock`, switches to `dock.page(10)`, saves a new profile & dev case, loads a stored `EvalRun` into Tab 3, toggles blind mode & parallel weight, saves a human review via UI handler, verifies KPI summary & SQLite `tuner_reviews` update, verifies `suggest` button disabled on `test` run, and closes `dock.close()` cleanly without leaked threads.
- [ ] **Step 2: Run `py -3 -m unittest test_tuner.TestTunerUI -v`**
  Expected: FAIL (`ImportError` / missing `tuner_ui`).
- [ ] **Step 3: Implement `tuner_ui.py`, wire into `app.py`, and bump `portable.py` version to `0.9`.**
- [ ] **Step 4: Run `py -3 -m unittest test_tuner.TestTunerUI -v`**
  Expected: PASS.

---

### Task 6: Full Regression, Smoke Test, Packaging & Release Docs (Phase 4B)

**Files:**
- Modify: `README.md` (add v0.9「能力优化」section & update module table)
- Modify: `RELEASE.md` (update release notes for v0.9)
- Modify: `.github/workflows/windows.yml` (update draft tag/filename references to `v0.9` / `0.9`)
- Verify: `py -3 -m unittest -v`, `py -3 app.py --smoke-test` (and `.\build.bat` if PyInstaller installed; otherwise record unverified scope clearly per spec §10.2)

- [ ] **Step 1: Update `README.md`, `RELEASE.md`, `.github/workflows/windows.yml` for v0.9.**
- [ ] **Step 2: Run full test suite & GUI smoke test**
  Run:
  ```powershell
  py -3 -m unittest -v
  py -3 app.py --smoke-test
  ```
  Expected: All existing 86 tests + all new `test_tuner.py` tests (T01–T17 + UI) PASS; `ModelDock smoke OK` with exit code `0` covering all 11 pages.
- [ ] **Step 3: Check `PyInstaller` availability & local backend probe (read-only)**
  - If `PyInstaller` is installed, run `.\build.bat` and `dist\ModelDock.exe --smoke-test`; otherwise explicitly report `build.bat` / real-backend status as unverified scope per spec §10.2.
- [ ] **Step 4: Review `git status` & `git diff --stat`** to confirm minimal, clean changes and zero stray files.
