## ModelDock v0.9 · 领域能力优化、独立评测与交付回归

下载 **ModelDock-0.9-win-x64.exe**，对照 SHA256SUMS.txt 校验后双击运行。适用于 Windows 11 x64，无需另装 Python。程序未签名，Windows 可能提示未知发布者。

- **免训练领域适配** 支持 5 套起点模板与本机模型一键起草，版本化管理 System Prompt、少样本示例与推理参数，并明确区分模型固化参数与评测控制参数。
- **隔离题集与混合打分** 支持按来源组划分 dev / test、跨集查重与曝光追踪；区分格式合规与内容正确（精确匹配、字段容差与微平均 F1、开放 Rubric 本机裁判），支持盲评、人工复核优先与 50/50 并行加权。
- **消融、重复与快照复现** 支持快速 A/B、逐步消融 A/B/C/D 与独立测试，采用阶段批处理与固定全量分母口径，内置 Qwen3 / DeepSeek-R1 思考段截断保护与离线重算。
- **跨后端交付与产物回归** 支持 Ollama `/api/create` 派生（三种少样本固化模式 + 禁止覆盖基座）与 LM Studio / llama.cpp 配置包导出（含 `manifest.json` 校验），直接调用实际产物做回归验证。
- **兼容修复** 修复 `portable.py` 在 Python 3.15 移除 `PureWindowsPath.is_reserved()` 导致的兼容问题。
