import gc
import io
import json
import os
import unittest
from unittest.mock import patch

import agent_lab
from engines import Model, Client, LLAMA
from mcp_probe import LocalMCP, read_response


def msg(content="", name=None, args=None, ident="A"):
    result={"role":"assistant","content":content}
    if name:
        result["tool_calls"]=[{"id":ident,"type":"function","function":{
            "name":name,"arguments":json.dumps(args)}}]
    return {"choices":[{"message":result}]}


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.row=Model(LLAMA,8080,"demo","loaded")
        self.enterContext(patch.object(Client,"models",return_value=[self.row]))
        self.responses=[msg('{"unit":"pcs","count":17}'),msg("READY"),msg(name="find_bin",args={"part":"G7"}),
            msg(name="check_stock",args={"bin":"B91"},ident="B"),msg("43")]

    def run_case(self):
        with patch.object(Client,"call",side_effect=self.responses) as post:
            result=agent_lab.score(self.row)
        return result,post

    def test_complete(self):
        result,post=self.run_case()
        self.assertEqual(result["score"],100)
        self.assertEqual(post.call_count,5)
        history=post.call_args.args[1]["messages"]
        self.assertEqual([m["tool_call_id"] for m in history if m["role"]=="tool"],["A","B"])
        self.assertEqual(json.loads(history[-1]["content"]),{"quantity":43})

    def test_wrong_argument(self):
        self.responses[3]=msg(name="check_stock",args={"bin":"G7"},ident="B")
        result,post=self.run_case()
        self.assertEqual((result["score"],post.call_count),(60,4))
        self.assertEqual(result["checks"][-1][1],"跳过")

    def test_tool_not_allowed(self):
        self.responses[2]=msg(name="other",args={})
        result,post=self.run_case()
        self.assertEqual((result["score"],post.call_count),(40,3))

    def test_malformed(self):
        self.responses[0]=msg("bad json")
        self.responses[1]=msg("READY","find_bin",{})
        self.responses[2]=msg("no tools")
        self.assertEqual(self.run_case()[0]["score"],0)

    def test_repeated_id(self):
        self.responses[3]=msg(name="check_stock",args={"bin":"B91"})
        self.assertEqual(self.run_case()[0]["score"],60)

    def test_wrong_final_value(self):
        self.responses[-1]=msg("44")
        self.assertEqual(self.run_case()[0]["score"],80)

    def test_offline_and_stop(self):
        with patch.object(Client,"call",side_effect=ConnectionRefusedError()):
            with self.assertRaises(ConnectionRefusedError):
                agent_lab.score(self.row)
            with self.assertRaises(InterruptedError):
                agent_lab.score(self.row,lambda:True)


class McpTests(unittest.TestCase):
    def test_json_sse_stream(self):
        raw=io.BytesIO(b': keepalive\n\ndata: {"method":"notifications/progress"}\n\ndata: {"id":2,"result":{}}\n\n')
        raw.getheader=lambda *_:"text/event-stream; charset=utf-8"
        self.assertEqual(read_response(raw,2)["id"],2)
        other=io.BytesIO(b'{"id":1}')
        other.getheader=lambda *_:"application/json"
        self.assertEqual(read_response(other,1)["id"],1)

    def test_session(self):
        from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
        import threading
        seen=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_POST(self):
                data=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append((data["method"],self.headers.get("Mcp-Session-Id"),self.headers.get("MCP-Protocol-Version")))
                if len(seen)==2:
                    self.send_response(202)
                    self.end_headers()
                    return
                if len(seen)==1:
                    result={"serverInfo":{"name":"demo","version":"1"},"capabilities":{"tools":{}},"protocolVersion":"2025-06-18"}
                elif len(seen)==3:
                    result={"tools":[],"nextCursor":"next"}
                else:
                    result={"tools":[{"name":"test","inputSchema":{"type":"object"}}]}
                self.send_response(200)
                self.send_header("Content-Type","application/json")
                self.send_header("Mcp-Session-Id","session1")
                self.end_headers()
                self.wfile.write(json.dumps({"id":data["id"],"jsonrpc":"2.0","result":result}).encode())
        with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
            runner=threading.Thread(target=server.serve_forever,daemon=True)
            runner.start()
            try:
                report=LocalMCP(server.server_port,"/mcp").inspect()
            finally:
                server.shutdown()
                runner.join()
        self.assertEqual(len(report),4)
        self.assertEqual([x[0] for x in seen],["initialize","notifications/initialized","tools/list","tools/list"])
        self.assertEqual(seen[-1][1:],("session1","2025-06-18"))

    def test_validation(self):
        with self.assertRaises(ValueError):
            LocalMCP(9000,"http://example.com")
        with self.assertRaises(ValueError):
            LocalMCP(9000,"/mcp").rpc("tools/call",{})
        c=LocalMCP(8000,"/mcp")
        init={"serverInfo":{"name":"s"},"capabilities":{"tools":{}},"protocolVersion":"2025-11-25"}
        with patch.object(c,"rpc",side_effect=[init,None,{"tools":[{"name":"x","inputSchema":{}}]}]):
            self.assertEqual(c.inspect()[-1][1],"异常")
        with patch.object(c,"rpc",return_value={"protocolVersion":"bad"}):
            with self.assertRaises(ValueError):
                c.inspect()

    @unittest.skipUnless(os.getenv("DISPLAY") or os.name=="nt","requires display")
    def test_report_view(self):
        self.addCleanup(gc.collect)
        from app import Dock
        from metrics import History
        with patch("dashboard.metrics.History",side_effect=lambda:History(":memory:")):
            w=Dock()
        try:
            w.page(4)
            w.graded(dict(time=100,model="demo",score=80,seconds=2,backend=LLAMA,
                          checks=[["test","通过","ok"]]))
            self.assertEqual(len(w.previous.get_children()),1)
            w.page(9)
            w.page(4)
            self.assertEqual(w.old["1"]["score"],80)
        finally:
            w.close()
