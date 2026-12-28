## Windows 11 x64 便携版

下载 **ModelDock-0.3-win-x64.exe**，双击运行，无需安装 Python。程序未签名，请用 PowerShell 的 `Get-FileHash .\ModelDock-0.3-win-x64.exe` 核对 SHA256SUMS.txt。

### 统一模型中心

- 同页查看 Ollama、LM Studio 和 llama.cpp 的本机模型与实例，支持修改端口。
- 支持加载、确认后卸载、回读状态。LM Studio 按实例卸载，llama.cpp 动态管理要求路由模式。
- 已加载的对话模型可以用相同提示词测速，显示输出 Token 数、端到端耗时与吞吐量。保留 v0.2 的显存和 Ollama 测速记录。

先启动对应服务，再点「刷新全部」。模型和推理服务需自行准备。llama.cpp 已用小型 GGUF 模型验证，Ollama 和 LM Studio 的管理接口通过模拟测试，尚未在 Windows 11 真机和 NVIDIA 实卡上验证。
