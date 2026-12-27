import os
import unittest
from unittest.mock import patch
import core as c


class Cases(unittest.TestCase):
    def setUp(self):
        tmp = c.tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = c.Path(tmp.name).resolve()
        self.store = self.root/"models"
        manifest = self.store/"manifests/registry.ollama.ai/library/demo/latest"
        manifest.parent.mkdir(parents=True)
        data = b"mock bytes"
        h = c.hashlib.sha256(data).hexdigest()
        self.blob = self.store/"blobs"/("sha256-"+h)
        self.blob.parent.mkdir()
        self.blob.write_bytes(data)
        layer = {"digest":"sha256:"+h, "size":len(data)}
        manifest.write_text(c.json.dumps({"config":layer,"layers":[layer]}))
        self.enterContext(patch.object(c,"STORE",self.store))

    @patch("core.api",return_value={"version":"demo"})
    def test_roundtrip(self, api):
        src = self.store
        for restore in [False,True]:
            plan = c.transfer(src,self.root,restore)
            c.transfer(src,self.root,restore,plan)
            with self.assertRaises(ValueError):
                c.transfer(src,self.root,restore)
            src = plan[2]
            self.assertEqual(c.assets(src,verify=True)[0],["demo:latest"])

    def test_corrupt(self):
        self.blob.write_bytes(b"X"*10)
        with self.assertRaises(ValueError):
            c.offline("demo:latest")
        plan = c.transfer(self.store,self.root,False)
        with self.assertRaises(ValueError):
            c.transfer(self.store,self.root,False,plan)
        self.assertFalse(plan[2].exists())

    def test_inventory(self):
        for f in ["a.gguf","b.bin"]:
            (self.root/f).write_bytes(b"test")
        with patch.object(c,"ROOTS",{}):
            self.assertIn("内容重复",c.inventory(self.root,True))

    @patch("core.api")
    def test_agent(self, api):
        api.side_effect = [{},{"message":{"content":'{"n":17}'}},{"message":{"tool_calls":[
            {"function":{"name":"record_number","arguments":{"n":17}}}]}}]
        self.assertEqual(c.agent("demo:latest").count("通过"),2)
        with self.assertRaises(ValueError):
            c.agent("demo:cloud")

    @patch("core.gpu",return_value=[(8192,1024)])
    @patch("core.api")
    def test_plan(self, api, gpu):
        api.return_value = {"models":[{"name":k,"size_vram":v*c.MB} for k,v in [("a",3000),("b",1600)]]}
        self.assertEqual(c.schedule(2500,set()),[(1600,"b")])
        self.assertEqual(c.schedule(2500,{"b"}),[(3000,"a")])
        with self.assertRaises(ValueError):
            c.schedule(5000,{"a"})
        self.assertFalse(c.schedule(1024,set()))
        with patch("time.sleep"):
            c.release(2500,set(),[(1600,"b")])
        api.assert_called_with("generate",{"model":"b","keep_alive":0,"stream":False})

    @patch("core.api",side_effect=ConnectionRefusedError())
    @patch("core.gpu",side_effect=FileNotFoundError())
    def test_no_service(self,*_):
        self.assertIn("11434",c.diagnose())

    @unittest.skipUnless(os.getenv("DISPLAY") or os.name=="nt","requires display")
    def test_ui(self):
        import app
        window = app.Dock()
        try:
            for i in range(len(app.pages)):
                window.page(i)
                window.update()
                self.assertEqual(window.titlebar.cget("text"),app.pages[i][0])
        finally:
            for job in window.tk.call("after","info"):
                window.after_cancel(job)
            window.close()
