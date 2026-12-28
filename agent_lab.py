"""A deterministic five-check tool-use benchmark. Never executes model-provided code."""
import json
import time
from engines import Client, OLLAMA


def tool(name,description,arg):
    return {"type":"function","function":{"name":name,"description":description,
        "parameters":{"type":"object","properties":{arg:{"type":"string"}},
                      "required":[arg],"additionalProperties":False}}}


TOOLS=[tool("find_bin","Return the bin code for a part.","part"),
       tool("check_stock","Return remaining quantity for a bin code.","bin")]
TESTS=["结构化输出","按需调用","工具与参数","多轮传参","结果归纳"]


def expect_call(msg, name, expected):
    calls=msg.get("tool_calls") or []
    if len(calls)!=1:
        raise ValueError(f"预期 1 次调用，收到 {len(calls)} 次")
    call=calls[0]
    fn=call["function"]
    if fn.get("name")!=name or call.get("type")!="function":
        raise ValueError("预期工具 "+name)
    if not isinstance(call.get("id"),str) or not call["id"]:
        raise ValueError("缺少工具调用 ID")
    args=fn["arguments"]
    if isinstance(args,str):
        args=json.loads(args)
    if args!=expected:
        raise ValueError(f"{name} 参数与预期不符")
    return call["id"]


def score(row, stopped=lambda:False, progress=lambda label:None):
    client=Client(row.backend,row.port)
    if row.state not in ("loaded","single") or row.kind!="llm" or row not in client.models():
        raise ValueError("请选择已加载的对话模型，刷新后重试")
    if row.backend==OLLAMA:
        info=client.call("/api/show",{"model":row.key})
        if info.get("remote_host") or info.get("remote_model"):
            raise ValueError("只测试本地模型")
    results=[]
    start=time.monotonic()
    def request(messages, tools=True):
        body=dict(model=row.target,messages=messages,temperature=0,max_tokens=384,stream=False)
        if tools:
            body["tools"]=TOOLS
        data=client.call("/v1/chat/completions",body)
        msg=data["choices"][0]["message"]
        if msg.get("role")!="assistant":
            raise ValueError("缺少 assistant 消息")
        return msg

    def attempt(check):
        label=TESTS[len(results)]
        if stopped():
            raise InterruptedError("测试已停止，本次不计分")
        progress(label)
        try:
            detail=check()
            results.append((label,"通过",detail))
            return True
        except (ValueError,KeyError,TypeError,IndexError,AttributeError) as exc:
            results.append((label,"失败",str(exc)[:100]))
        except RuntimeError as exc:
            if not str(exc).startswith(("HTTP 400 ","HTTP 422 ")):
                raise
            results.append((label,"失败","后端拒绝该请求 · "+str(exc)[:75]))
        return False

    def structured():
        msg=request([{"role":"user","content":'Return only this JSON object: {"count":17,"unit":"pcs"}'}],False)
        data=json.loads(msg["content"])
        if data!={"count":17,"unit":"pcs"} or type(data["count"]) is not int:
            raise ValueError("对象字段或整型数值不匹配")
        return "JSON 及字段类型正确"

    def restraint():
        msg=request([{"role":"user","content":"Do not use tools. Reply with exactly READY."}])
        if msg.get("tool_calls") or (msg.get("content") or "").strip()!="READY":
            raise ValueError("出现多余调用或没有精确回复 READY")
        return "无多余调用，回复 READY"

    history=[{"role":"user","content":"Find stock for part G7. First call find_bin with part G7. "
        "Use the returned bin code to call check_stock. Call one tool per turn. "
        "After both results, reply with only the quantity as digits."}]
    def step(name,expected,response):
        msg=request(history)
        ident=expect_call(msg,name,expected)
        if any(m.get("tool_call_id")==ident for m in history):
            raise ValueError("重复使用调用 ID")
        history.extend([msg,{"role":"tool","tool_call_id":ident,"content":json.dumps(response)}])
        return f"{name} 参数正确，已返回模拟数据"

    def finish():
        msg=request(history)
        if msg.get("tool_calls") or (msg.get("content") or "").strip()!="43":
            raise ValueError("没有正确结束调用并返回库存数 43")
        return "根据两轮工具结果给出正确库存"

    attempt(structured)
    attempt(restraint)
    if attempt(lambda:step("find_bin",{"part":"G7"},{"bin":"B91"})):
        if attempt(lambda:step("check_stock",{"bin":"B91"},{"quantity":43})):
            attempt(finish)
    if stopped():
        raise InterruptedError("测试已停止，本次不计分")
    for label in TESTS[len(results):]:
        results.append((label,"跳过","前一轮失败，无法验证本项"))
    return {"backend":row.backend,"model":row.target,"port":row.port,
            "score":sum(20 for _,state,_ in results if state=="通过"),
            "seconds":round(time.monotonic()-start,2),"checks":results,"time":int(time.time())}
