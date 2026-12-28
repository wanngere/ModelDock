import gc
import os
import socket
import time
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import patch,Mock

import health as h
from engines import OLLAMA,STUDIO,LLAMA,PORTS,Model


def conn(pid,ip="",port=1234):
    return Obj(pid=pid,status="ESTABLISHED" if ip else "LISTEN",type=socket.SOCK_STREAM,
               laddr=Obj(ip="127.0.0.1",port=port),raddr=Obj(ip=ip,port=443) if ip else ())


class Health(unittest.TestCase):
    def test_invalid(self):
        for value in ("",0,1234,"NaN",99999):
            plan=h.diagnose({**PORTS,OLLAMA:value})
            self.assertEqual(plan.ports,PORTS)

    @patch("health.core.gpu",return_value=[(4096,150)])
    @patch("health.psutil.net_connections",return_value=[])
    def test_port_repair(self,*args):
        with patch("health.Client") as client:
            client.return_value.models.side_effect=[[],ConnectionRefusedError(),[],[]]
            client.return_value.call.return_value={"models":[]}
            plan=h.diagnose({**PORTS,STUDIO:2222})
            self.assertEqual(plan.ports,{STUDIO:1234})
            client.assert_any_call(STUDIO,1234,auth=False)
            self.assertIn("显存紧张","".join(plan.lines))

    @patch("health.server_exe",return_value=h.Path("ollama.exe"))
    @patch("health.core.gpu",return_value=[])
    @patch("health.Client.models",side_effect=ConnectionRefusedError())
    def test_start_when_free(self,*args):
        with patch("health.psutil.net_connections",return_value=[]):
            self.assertTrue(h.diagnose(PORTS).launch)
        with patch("health.psutil.net_connections",return_value=[conn(os.getpid(),port=11434)]):
            self.assertFalse(h.diagnose(PORTS).launch)
            with self.assertRaises(h.CheckError):
                h.start_ollama()

    @patch("health.Client.models",return_value=[])
    @patch("health.server_exe",return_value=h.Path("ollama.exe"))
    @patch("health.psutil.net_connections",return_value=[])
    @patch("health.subprocess.Popen")
    def test_start_local(self,popen,*args):
        popen.return_value.poll.return_value=None
        h.start_ollama()
        env=popen.call_args.kwargs["env"]
        self.assertEqual(env["OLLAMA_NO_CLOUD"],"1")
        self.assertEqual(env["OLLAMA_HOST"],"127.0.0.1:11434")

    def test_explain(self):
        for exc,text in [(TimeoutError(),"超时"),(RuntimeError("401 secret"),"鉴权"),
                         (RuntimeError("out of memory"),"内存"),(RuntimeError("HTTP 404"),"接口")]:
            self.assertIn(text,h.explain(exc))
            self.assertNotIn("secret",h.explain(exc))

    @patch("health.interfaces",return_value=[])
    @patch("health.psutil.Process")
    def test_connections(self,proc,_):
        proc.return_value.children.return_value=[Obj(pid=2)]
        rows=[conn(1),conn(1,"::1"),conn(2,"::ffff:127.0.0.1"),conn(3,"192.0.2.5")]
        with patch("health.psutil.net_connections",return_value=rows):
            data=h.monitor(1234,lambda:None,lambda _:None)
            self.assertTrue(data.quiet)
            self.assertIn("100 / 100",h.grade(True,True,True,data))
            rows.append(conn(2,"192.0.2.2"))
            data.sample(1234)
            self.assertEqual(len(data.links),1)
            self.assertFalse(data.quiet)
            self.assertIn("90 / 100",h.grade(True,True,True,data))
            self.assertNotIn("测试通过",h.grade(True,True,True,data))

    @patch("health.psutil.net_connections",side_effect=PermissionError)
    @patch("health.psutil.net_if_stats",return_value={})
    def test_unknown(self,*args):
        data=h.monitor(1234,lambda:None,lambda _:None)
        self.assertFalse(data.quiet)
        self.assertFalse(data.isolated)
        self.assertIn("70 / 100",h.grade(True,True,True,data))

    def test_active(self):
        data=h.Evidence(2,2,adapters={"wifi"})
        self.assertIn("80 / 100",h.grade(True,True,True,data))
        self.assertNotIn("测试通过",h.grade(True,True,False,h.Evidence(2,2)))

    def test_local_listener(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            sock.listen()
            data=h.monitor(sock.getsockname()[1],lambda:None,lambda _:None)
            self.assertGreaterEqual(data.samples,2)
            self.assertEqual(data.observed,data.samples,data.report())

    def test_missing_owner(self):
        with patch("health.psutil.net_connections",return_value=[]):
            data=h.monitor(1234,lambda:None,lambda _:None)
        self.assertFalse(data.quiet)

    @patch("health.monitor",side_effect=lambda port,task,notify:task() or h.Evidence(2,2))
    def test_inference(self,_):
        row=Model(STUDIO,1234,"demo","loaded","inst")
        with patch("health.Client") as cl:
            client=cl.return_value
            client.backend=STUDIO
            client.models.return_value=[row]
            for text,expected in [("","65 / 100"),("OK","100 / 100")]:
                client.call.return_value={"choices":[{"message":{"content":text}}]}
                self.assertIn(expected,h.assess(row,print))
                self.assertEqual(client.call.call_args.args[1]["model"],"inst")

    @patch("health.monitor",side_effect=lambda port,task,notify:task() or h.Evidence(2,2))
    def test_cloud_refused(self,_):
        row=Model(OLLAMA,11434,"demo","loaded")
        with patch("health.Client") as cl:
            client=cl.return_value
            client.backend=OLLAMA
            client.models.return_value=[row]
            client.call.return_value={"remote_host":"example.org"}
            self.assertIn("阻止推理",h.assess(row,print))
            client.call.assert_called_once_with("/api/show",{"model":"demo"})

    def test_manifest(self):
        row=Model(OLLAMA,11434,"demo","loaded")
        client=Mock(backend=OLLAMA)
        client.models.return_value=[row]
        digest="e"*64
        assets=([],{h.core.STORE/"manifests/demo":digest})
        with patch("health.core.assets",return_value=assets):
            client.call.side_effect=[{},{"models":[{"name":"demo","digest":"other"}]},
                                     {},{"models":[{"name":"demo","digest":digest}]}]
            with self.assertRaises(h.CheckError):
                h.verify_local(client,row)
            self.assertIn("SHA-256",h.verify_local(client,row))

    @unittest.skipUnless(os.getenv("DISPLAY") or os.name=="nt","requires display")
    def test_ui_repair(self):
        self.addCleanup(gc.collect)
        from app import Dock
        from metrics import History
        with patch("dashboard.metrics.History",side_effect=lambda:History(":memory:")):
            w=Dock()
        try:
            w.page(0)
            w.ports[LLAMA].set("bad")
            plan=h.diagnose(w.raw_ports())
            with patch("health_ui.messagebox.askyesno",return_value=True),patch("health.diagnose",side_effect=[plan,h.Diagnosis(["正常"])]) as diag:
                w.repair()
                start=time.monotonic()
                while w.busy and time.monotonic()-start<8:
                    w.update()
                    time.sleep(.01)
                self.assertEqual(diag.call_count,2)
                self.assertEqual(w.server_ports(),PORTS)
                self.assertIn("复检",w.out.get("1.0","end"))
        finally:
            w.close()
