## ModelDock v0.5 · Windows 11 x64

下载 **ModelDock-0.5-win-x64.exe**，退出旧版后双击运行，保留原有历史数据。无需安装 Python。程序未签名，可使用 PowerShell 的 `Get-FileHash .\ModelDock-0.5-win-x64.exe` 核对 SHA256SUMS.txt。

### 本次更新

- 新增资源总览，展示 CPU、内存、显存、磁盘、本机推理服务和调度规则。调整导航、表格、选项卡和状态色。
- Agent 测试接入 Ollama、LM Studio 与 llama.cpp。通过两轮模拟库存工具调用检查参数传递及最终回答。
- 5 项固定用例各 20 分，展示失败原因，保留最近 100 次报告，可导出 JSON。
- 可单独检查本机 MCP 服务的 Streamable HTTP 握手、工具发现、分页和输入结构。不会调用外部工具。

模型评分反映所选模型与后端在固定任务上的表现。MCP 服务检查仅支持本机免鉴权端点，不含 stdio 传输和实际工具执行。使用 llama.cpp 与 Qwen2.5-0.5B-Instruct、Python FastMCP 进行了实测。未在 Windows 11 实机、NVIDIA 实卡或真实 LM Studio、Ollama 服务上完成这一版的全链路验证。
