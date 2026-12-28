## ModelDock v0.4 · Windows 11 x64

下载 **ModelDock-0.4-win-x64.exe**，退出旧版后直接运行，保留历史数据。无需安装 Python。程序未签名，可用 PowerShell 的 `Get-FileHash .\ModelDock-0.4-win-x64.exe` 核对 SHA256SUMS.txt。

- 统一调度 Ollama、LM Studio 和 llama.cpp 路由模式的驻留实例，支持预览计划、保护名单和执行后复测。
- 新增逐实例闲置释放，默认关闭。可选择仅在预留不足时执行。应用预算按进程名称匹配，支持软预留和超额提示。
- 在「显存调度」查看最近 200 条操作记录。更新规则或重启后需要重新开启自动释放。

调度需要单张 NVIDIA 显卡和 nvidia-smi。预算不会硬性限制进程。活动判断依赖连接采样，可能漏掉短请求或应用内部推理。请仅对可中断实例开启自动释放。未报告的应用占用按全额预留。

已用真实 llama.cpp 服务和模拟显存压力验证闲置卸载。Ollama 和 LM Studio 采用模拟测试，尚未在 Windows 11 真机和 NVIDIA 实卡上验证。
