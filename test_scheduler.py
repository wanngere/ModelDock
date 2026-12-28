import gc
import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import scheduler as s
from engines import Client, Model, OLLAMA, STUDIO, LLAMA


def fixture():
    rows=[s.Entry(Model(b,p,"tiny","loaded"),size) for b,p,size in
          [(OLLAMA,11434,2500),(LLAMA,8080,1800),(STUDIO,1234,None)]]
    return s.Snapshot(8192,500,2200,{},rows,set(),[],{11434:1,8080:2,1234:3})


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.snap=fixture()
        self.a,self.b,self.c=self.snap.rows
        self.p=s.Policy(base=2200,minutes=1)

    def test_smallest_fit_then_recheck_unknown(self):
        self.assertEqual(s.choose(self.snap,self.p,{}),[self.b])
        self.snap.goal=8100
        self.assertEqual(s.choose(self.snap,self.p,{}),[self.a,self.b,self.c])

    def test_busy_and_protected(self):
        self.p.protected=[self.b.identity]
        self.snap.busy.add(self.a.model.port)
        self.assertEqual(s.choose(self.snap,self.p,{}),[self.c])
        self.snap.busy.add(self.c.model.port)
        self.assertFalse(s.choose(self.snap,self.p,{}))

    def test_automatic_limits(self):
        armed={self.a.identity,self.b.identity,self.c.identity}
        self.assertFalse(s.choose(self.snap,self.p,{},armed))
        ages={k:60 for k in armed}
        self.assertFalse(s.choose(self.snap,self.p,ages,set()))
        self.assertEqual(s.choose(self.snap,self.p,ages,armed),[self.b])
        self.snap.free=4000
        self.assertFalse(s.choose(self.snap,self.p,ages,armed))
        self.p.pressure_only=False
        self.assertEqual(len(s.choose(self.snap,self.p,ages,armed)),1)

    def test_idle_reset_on_connection_and_gap(self):
        clock=s.IdleClock()
        for t in range(0,61,6):
            ages=clock.update(self.snap,t)
        self.assertEqual(ages[self.a.identity],60)
        self.snap.busy.add(11434)
        self.assertNotIn(self.a.identity,clock.update(self.snap,66))
        self.snap.busy.clear()
        self.assertEqual(clock.update(self.snap,72)[self.a.identity],0)
        self.assertEqual(clock.update(self.snap,150)[self.c.identity],0)

    def test_lease_and_process_change(self):
        clock=s.IdleClock()
        clock.update(self.snap,0)
        self.snap.rows[0]=replace(self.a,mark="renewed")
        self.snap.listeners[8080]=4
        ages=clock.update(self.snap,10)
        self.assertEqual([ages[r.identity] for r in self.snap.rows],[0,0,10])

    def test_budget(self):
        self.p.budgets={"a.exe":2048,"b.exe":1024}
        self.assertEqual(s.target(self.p,{},8192),2200)
        self.assertEqual(s.target(self.p,{"a.exe":1024,"b.exe":None},8192),4248)
        self.assertEqual(s.target(self.p,{"a.exe":3000},8192),2200)
        self.assertEqual(s.target(self.p,{"a.exe":None},3000),3000)

    @patch("scheduler.smi",return_value="11, 512\n12, [N/A]")
    @patch("scheduler.psutil.process_iter",return_value=[
        SimpleNamespace(pid=11,info={"name":"X.EXE"}), SimpleNamespace(pid=12,info={"name":"y.exe"})])
    def test_unknown_wddm(self,*_):
        self.assertEqual(s.processes({"x.exe":800,"y.exe":1024}),{"x.exe":512,"y.exe":None})

    @patch("scheduler.smi",return_value="8000, 500\n8000, 7000")
    def test_multigpu(self,_):
        with self.assertRaises(ValueError):
            s.memory()

    @patch("scheduler.memory",return_value=(8192,4000))
    @patch("scheduler.Client.perform")
    def test_stop_if_met(self,perform,_):
        s.execute([self.a],self.snap,self.p)
        perform.assert_not_called()

    @patch("scheduler.memory",return_value=(8192,500))
    @patch("scheduler.connections",return_value=({8080:77},set()))
    @patch("scheduler.Client.perform")
    def test_replaced_pid(self,perform,*_):
        s.execute([self.b],self.snap,self.p)
        perform.assert_not_called()

    @patch("scheduler.memory",return_value=(8192,500))
    @patch("scheduler.connections",side_effect=[({8080:2},set()),({8080:2},{8080})])
    @patch("scheduler.Client.call",return_value={"data":[{"id":"tiny","status":{"value":"loaded"}}]})
    def test_new_connection_before_post(self,call,*_):
        note=s.execute([self.b],self.snap,self.p)
        self.assertIn("已停止",note)
        call.assert_called_once_with("/models")

    @patch("scheduler.memory",side_effect=[(8192,500),(8192,3400),(8192,3400)])
    @patch("scheduler.connections",return_value=({11434:1},set()))
    @patch("scheduler.Client.perform")
    @patch("scheduler.time.sleep")
    def test_stop_after_one(self,_,perform,*args):
        result=s.execute([self.a,self.b],self.snap,self.p)
        self.assertEqual(perform.call_count,1)
        self.assertIn("3400",result)

    def test_readings(self):
        with patch.object(Client,"call",side_effect=[{"models":[{"name":"a"}]},
                {"models":[{"name":"a","size_vram":5*s.MIB,"expires_at":"date"}]}]):
            item=Client(OLLAMA,11434).models()[0]
            self.assertEqual((item.vram,item.activity),(5,"date"))
        devices=[{"kind":"host","model":200*s.MIB},{"kind":"device","model":100*s.MIB,"context":8*s.MIB}]
        with patch.object(Client,"call",return_value={"data":[{"id":"b","memory":{"effective":{"devices":devices}}}]}):
            self.assertEqual(Client(LLAMA,8080).models()[0].vram,108)

    @unittest.skipUnless(os.getenv("DISPLAY") or os.name=="nt","requires display")
    def test_ui_policy(self):
        self.addCleanup(gc.collect)
        from app import Dock
        from metrics import History
        with patch("dashboard.metrics.History",side_effect=lambda:History(":memory:")):
            w=Dock()
        try:
            w.page(1)
            w.snap=self.snap
            w.draw_policy()
            self.assertEqual(len(w.residents.get_children()),3)
            w.residents.selection_set("1")
            w.change_model(True)
            self.assertIn(self.b.identity,w.policy.protected)
            w.change_model(False)
            self.assertFalse(w.armed)
            w.budget_rule()
            self.assertIn("blender.exe",w.policy.budgets)
            self.assertIn("blender.exe",w.history.db.execute("SELECT data FROM policy").fetchone()[0])
            w.residents.selection_set("0")
            with patch("policy_ui.messagebox.askyesno",return_value=True):
                w.change_model(False)
            self.assertIn(self.a.identity,w.armed)
            w.toggle()
            self.assertFalse(w.armed)
        finally:
            w.close()
