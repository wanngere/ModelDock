import gc
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from metrics import History, benchmark


class MetricsTests(unittest.TestCase):
    def test_ranges_and_retention(self):
        h=History(":memory:")
        self.addCleanup(h.db.close)
        h.add([(8000,4000),(4000,1000)],1000000)
        h.add([(8000,2000)],1000060)
        h.add([(8000,4000)],1000061)
        self.assertEqual(h.stats(0,1000061,60),[(2,5000,6000),(1,4000,4000)])
        self.assertEqual(h.stats(1,1000061,60)[1][2],3000)
        h.add([(8000,8000)],2000000)
        self.assertEqual(h.points(0,2000000,2000000),[(2000000,0,8000)])

    def test_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"data.db"
            h=History(path)
            for name,speed in [("a",2),("b",3),("a",4)]:
                h.save((100,name,"demo",speed,0.1,4))
            h.db.close()
            h=History(path)
            self.assertEqual([r[3] for r in h.runs("a")],[4,2])
            self.assertEqual(h.models(),["a","b"])
            h.db.close()

    @patch("core.local")
    @patch("core.api")
    def test_speed(self, api, local):
        api.side_effect=[{"version":"demo"},dict(eval_count=100,eval_duration=2e9,
                          load_duration=1e8,total_duration=3e9)]
        self.assertEqual(benchmark("demo")[3:],(50,100,3))
        local.assert_called_once_with("demo")

    @patch("core.local")
    @patch("core.api")
    def test_no_speed(self,api,local):
        api.side_effect=[{"version":"demo"},{}]
        with self.assertRaises(ValueError):
            benchmark("demo")


class VisualTests(unittest.TestCase):
    @unittest.skipUnless(__import__("os").getenv("DISPLAY") or __import__("os").name=="nt","requires display")
    @patch("core.gpu",return_value=[(8192,4096),(16384,4096)])
    @patch("dashboard.metrics.History",side_effect=lambda:History(":memory:"))
    def test_live_and_compare(self,history,gpu):
        self.addCleanup(gc.collect)
        from app import Dock
        d=Dock()
        d.page(6)
        try:
            d.update()
            if d.future is not None:
                d.future.result()
            d.after(400,d.quit)
            d.mainloop()
            self.assertEqual(d.kpis[0].cget("text"),"50.0%")
            d.index=1
            d.window(300)
            self.assertEqual(d.kpis[0].cget("text"),"75.0%")
            d.toggle()
            self.assertFalse(d.live)
            for speed in (10,15):
                d.history.save((10000,"demo","test",speed,100,1))
            d.page(7)
            d.update()
            self.assertIn("+50.0%",d.summary.cget("text"))
        finally:
            d.close()
