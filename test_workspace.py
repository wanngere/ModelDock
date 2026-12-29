import gc
import os
from types import SimpleNamespace
import tkinter as tk
from tkinter import ttk
import unittest
from unittest.mock import patch

from app import Dock, pages
from engines import Model, OLLAMA, STUDIO
from metrics import History


@unittest.skipUnless(os.getenv("DISPLAY") or os.name == "nt", "requires display")
class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(gc.collect)
        for mock in (patch("dashboard.metrics.History", side_effect=lambda: History(":memory:")),
                     patch("core.gpu", return_value=[]),
                     patch("workbench.discover", return_value=([], []))):
            mock.start()
            self.addCleanup(mock.stop)
        self.app = Dock()
        self.addCleanup(self.app.close)
        self.app.update()

    def test_first_paint_and_compact_navigation(self):
        app = self.app
        self.assertTrue(app.graph.winfo_viewable())
        self.assertGreater(app.graph.winfo_width(), 200)
        app.geometry("900x620")
        app.update()
        self.assertTrue(app.collapsed)
        self.assertEqual({i for i, b in app.tabs if b.winfo_viewable()}, set(range(len(pages))))
        app.page(10)
        app.update()
        self.assertTrue(app.sx.winfo_ismapped())
        self.assertTrue(app.sy.winfo_ismapped())
        app.tuner_idea.set("保留编辑内容")
        app.toggle_sidebar()
        app.update()
        self.assertFalse(app.collapsed)
        self.assertEqual(app.tuner_idea.get(), "保留编辑内容")
        self.assertTrue(all(b.winfo_viewable() for _, b in app.tabs))
        app.view.yview_moveto(1)
        app.page(8)
        app.update()
        self.assertEqual(app.view.yview()[0], 0)

    def test_jump_by_alias(self):
        app = self.app
        app.open_jump()
        win = app.grab_current()
        entry = next(c for c in win.winfo_children() if isinstance(c, ttk.Entry))
        choices = next(c for c in win.winfo_children() if isinstance(c, tk.Listbox))
        entry.insert(0, "prompt")
        app.update()
        self.assertEqual(choices.size(), 1)
        self.assertIn("能力优化", choices.get(0))
        choices.event_generate("<ButtonRelease-1>", x=10, y=8)
        app.update()
        self.assertEqual(app.current, 10)

    def test_filtered_rows_retain_inventory_ids(self):
        app = self.app
        app.page(8)
        items = [Model(OLLAMA, 11434, "tiny", "unloaded"),
                 Model(STUDIO, 1234, "local", "loaded", "Test-Instance")]
        app.populate((items, ["ok"]), items[1])
        app.model_query.set("test-instance")
        self.assertEqual(app.listing.get_children(), ("1",))
        self.assertEqual(app.listing.selection(), ("1",))
        app.model_query.set("zzz")
        self.assertFalse(app.listing.selection())
        self.assertEqual(app.no_models.winfo_manager(), "place")
        app.reset_filters()
        self.assertEqual(app.listing.get_children(), ("0", "1"))
        app.loaded_only.set(True)
        app.filter_models()
        self.assertEqual(app.listing.get_children(), ("1",))

    def test_trend_range_and_hover(self):
        app = self.app
        app.trends.clear()
        app.trends.extend([(100, 25, 32, None), (139, 34, 44, None), (141, 24, 44, None)])
        app.select_span(30)
        self.assertEqual(len(app.samples), 2)
        app.select_span(60)
        self.assertEqual(len(app.samples), 3)
        app.inspect_trend(SimpleNamespace(x=app.samples[-1][0]))
        labels = [app.graph.itemcget(i, "text") for i in app.graph.find_withtag("cursor")
                  if app.graph.type(i) == "text"]
        self.assertIn("24.0%", labels)
        self.assertIn("—", labels)

    def test_collapsed_nav_tooltip_clears_on_page_switch(self):
        app = self.app
        app.geometry("900x620")
        app.update()
        self.assertTrue(app.collapsed)
        target_idx, target_btn = next((i, b) for i, b in app.tabs if i == 8)
        app.nav_hover(target_btn, target_idx)
        self.assertIsNotNone(getattr(app, "nav_tip", None))
        app.page(target_idx)
        self.assertIsNone(getattr(app, "nav_tip", None))

    def test_home_service_probe_exception_does_not_crash_tick(self):
        from concurrent.futures import Future
        app = self.app
        app.page(9)
        bad = Future()
        bad.set_exception(RuntimeError("probe boom"))
        app.server_future = bad
        app.server_due = 10**12
        app.update_home()
        self.assertIsNone(app.server_future)
        self.assertIsNone(app.home_status)
        self.assertIn("异常", app.scan_time.cget("text"))
