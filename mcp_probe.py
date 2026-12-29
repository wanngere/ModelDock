"""Read-only MCP discovery on IPv4 loopback, using Streamable HTTP."""
import http.client
import json
import re
import time

from portable import VERSION

VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26")
LIMIT = 2 * 1024 * 1024


def read_response(response, request_id):
    mime = response.getheader("Content-Type", "").split(";")[0].strip().lower()
    if mime == "application/json":
        raw = response.read(LIMIT+1)
        if len(raw)>LIMIT:
            raise ValueError("响应超过 2 MiB")
        return json.loads(raw)
    if mime != "text/event-stream":
        raise ValueError("需要 JSON 或 SSE 响应")
    deadline = time.monotonic()+12
    remaining = LIMIT
    lines = []
    while remaining>0 and time.monotonic()<deadline:
        raw = response.readline(remaining)
        if not raw:
            break
        remaining -= len(raw)
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            lines.append(line[5:].lstrip())
        elif not line and lines:
            message = "\n".join(lines)
            lines.clear()
            if message.strip():
                event = json.loads(message)
                if event.get("id")==request_id and "method" not in event:
                    return event
    raise ValueError("未收到匹配的 SSE 响应")


class LocalMCP:
    def __init__(self, port, path):
        self.port=int(port)
        if not 1<=self.port<=65535 or not re.fullmatch(r"/[a-zA-Z0-9_./%-]*",path):
            raise ValueError("请输入有效端口和以 / 开头的本机路径，不能带查询参数")
        self.path=path
        self.session=None
        self.version=None
        self.serial=0

    def rpc(self, method, params):
        if method not in ("initialize","notifications/initialized","tools/list"):
            raise ValueError("外部服务只允许握手与读取工具清单")
        self.serial+=1
        packet={"jsonrpc":"2.0","method":method,"params":params}
        notification=method.startswith("notifications/")
        if not notification:
            packet["id"]=self.serial
        headers={"Content-Type":"application/json","Accept":"application/json, text/event-stream"}
        if self.session:
            headers["Mcp-Session-Id"]=self.session
        if self.version:
            headers["MCP-Protocol-Version"]=self.version
        conn=http.client.HTTPConnection("127.0.0.1", self.port,timeout=8)
        try:
            conn.request("POST",self.path,json.dumps(packet),headers)
            res=conn.getresponse()
            if notification and res.status==202:
                return
            if res.status!=200 or notification:
                raise ValueError(f"{method} 收到 HTTP {res.status}，请检查路径、鉴权和传输类型")
            reply=read_response(res,self.serial)
            if reply.get("jsonrpc")!="2.0" or reply.get("id")!=self.serial:
                raise ValueError("JSON-RPC 版本或消息 ID 不匹配")
            if "error" in reply or not isinstance(reply.get("result"),dict):
                raise ValueError(f"{method} 未返回有效 result")
            if method=="initialize":
                self.session=res.getheader("Mcp-Session-Id")
            return reply["result"]
        finally:
            conn.close()

    def inspect(self):
        info=self.rpc("initialize",{"protocolVersion":VERSIONS[0],"capabilities":{},
            "clientInfo":{"name":"ModelDock","version":VERSION}})
        self.version=info.get("protocolVersion")
        if self.version not in VERSIONS:
            raise ValueError("协议协商失败，未识别服务端版本")
        name=info["serverInfo"]["name"]
        capabilities=info["capabilities"]
        if not isinstance(name,str) or not isinstance(capabilities,dict):
            raise ValueError("服务信息格式无效")
        self.rpc("notifications/initialized",{})
        report=[("协议握手","通过",f"{name[:70]}  ·  {self.version}"),("初始化通知","通过","HTTP 202")]
        if "tools" not in capabilities:
            return report+[("工具发现","未声明","此服务没有声明 tools 能力")]
        params={}
        names=set()
        invalid=[]
        for _ in range(20):
            result=self.rpc("tools/list",params)
            if not isinstance(result.get("tools"),list):
                raise ValueError("tools/list 没有返回数组")
            for item in result["tools"]:
                key=item.get("name")
                schema=item.get("inputSchema")
                if not isinstance(key,str) or not key or key in names:
                    raise ValueError("工具名缺失或重复")
                names.add(key)
                if not isinstance(schema,dict) or schema.get("type")!="object" or not isinstance(schema.get("properties",{}),dict):
                    invalid.append(key)
            if not result.get("nextCursor"):
                break
            params={"cursor":result["nextCursor"]}
        else:
            raise ValueError("工具清单超过 20 页，检查未完成")
        report.append(("工具发现","通过",f"{len(names)} 个工具  ·  "+", ".join(sorted(names)[:8])[:180]))
        report.append(("参数结构","异常" if invalid else "通过" if names else "无样本",
                       ", ".join(invalid[:5])[:140] if invalid else "检查 inputSchema 对象和 properties 类型"))
        return report
