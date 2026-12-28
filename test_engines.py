import os
import unittest
from unittest.mock import patch
from engines import Client, Model, LLAMA, OLLAMA, STUDIO, discover


class EngineTests(unittest.TestCase):
    def test_ollama(self):
        c = Client(OLLAMA,11434)
        tags = {"models":[{"name":"tiny"},{"name":"big:cloud"}]}
        empty = {"models":[]}
        running = {"models":[{"name":"tiny"}]}
        with patch.object(c,"call",side_effect=[tags,empty,{}, {},tags,running]) as call:
            c.perform(Model(OLLAMA,11434,"tiny","unloaded"),"load")
            call.assert_any_call("/api/generate",{"model":"tiny","stream":False,"keep_alive":"10m"})
        with patch.object(c,"call",side_effect=[tags,running,{}, {},tags,empty]) as call:
            c.perform(Model(OLLAMA,11434,"tiny","loaded"),"unload")
            call.assert_any_call("/api/generate",{"model":"tiny","stream":False,"keep_alive":0})

    def test_studio_instances(self):
        c = Client(STUDIO,1234)
        def listing(*ids):
            return {"models":[{"key":"tiny","loaded_instances":[{"id":i} for i in ids]}]}
        with patch.object(c,"call",side_effect=[listing(),{},listing("x")]) as call:
            c.perform(Model(STUDIO,1234,"tiny","unloaded"),"load")
            call.assert_any_call("/api/v1/models/load",{"model":"tiny"})
        with patch.object(c,"call",side_effect=[listing("x","y"),{},listing("x")]) as call:
            c.perform(Model(STUDIO,1234,"tiny","loaded","y"),"unload")
            call.assert_any_call("/api/v1/models/unload",{"instance_id":"y"})

    def test_request_and_speed(self):
        for b in (STUDIO,LLAMA,OLLAMA):
            c = Client(b,1234)
            row = Model(b,1234,"tiny","loaded","alias" if b==STUDIO else "")
            with patch.object(c,"call",return_value={"choices":[{"message":{"content":"ok"}}],
                    "usage":{"completion_tokens":24}}) as call, patch(
                    "engines.time.perf_counter",side_effect=[1,3]):
                result = c.benchmark(row)
                self.assertEqual(result[-2: ],(24,2))
                self.assertEqual(call.call_args.args[1]["model"],row.target)
                self.assertEqual(call.call_args.args[0],"/v1/chat/completions")

    def test_stale_and_single(self):
        c = Client(LLAMA,8080)
        with patch.object(c,"call",return_value={"data":[{"id":"tiny"}]}) as call:
            with self.assertRaises(ValueError):
                c.perform(Model(LLAMA,8080,"tiny","loaded"),"unload")
            with self.assertRaises(ValueError):
                c.perform(c.models()[0],"unload")
            self.assertTrue(all(len(x.args)==1 for x in call.call_args_list))

    def test_isolation(self):
        def lookup(c):
            if c.backend==STUDIO:
                raise ConnectionRefusedError()
            return [Model(c.backend,c.port,"tiny","unloaded")]
        with patch.object(Client,"models",lookup):
            rows,flags=discover({STUDIO:1234,LLAMA:8080})
            self.assertEqual(len(rows),1)
            self.assertIn("未启动",flags[0])

    def test_missing_usage(self):
        c = Client(STUDIO,1234)
        with patch.object(c,"call",return_value={"choices":[{}]}):
            with self.assertRaises(ValueError):
                c.benchmark(Model(STUDIO,1234,"tiny","loaded"))

    def test_router(self):
        c = Client(LLAMA,8080)
        def listing(value):
            return {"data":[{"id":"tiny","status":{"value":value}}]}
        for before,action,after in [("loaded","unload","unloaded"),("unloaded","load","loaded")]:
            with patch.object(c,"call",side_effect=[listing(before),{"success":True},listing(after)]) as call:
                c.perform(Model(LLAMA,8080,"tiny",before),action)
                call.assert_any_call("/models/"+action,{"model":"tiny"})

    @unittest.skipUnless(os.getenv("DISPLAY") or os.name=="nt","requires display")
    def test_hub(self):
        from app import Dock
        from metrics import History
        with patch("dashboard.metrics.History",side_effect=lambda:History(":memory:")):
            window = Dock()
        try:
            item=Model(STUDIO,1234,"tiny","loaded","x")
            window.populate(([item],["ok"]),item)
            self.assertEqual(window.listing.selection(),("0",))
            window.ports[STUDIO].set("1235")
            window.manage("unload")
            self.assertIn("刷新",window.feedback.get())
        finally:
            for job in window.tk.call("after","info"):
                window.after_cancel(job)
            window.close()
