import gc
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import library as lib


class LibraryTests(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name).resolve()
        self.roots={"测试":self.root}
        self.a=self.root/"模型.gguf"
        self.b=self.root/"b.gguf"
        for path in (self.a,self.b):
            path.write_bytes(b"GGUF-demo")

    def record(self):
        catalog=lib.scan(self.roots,True)
        item=next(f for f in catalog.items if f.path==self.b)
        return lib.plan(item,catalog.keeper(item))

    def test_same_size(self):
        self.b.write_bytes(b"GGUF-fake")
        c=lib.scan(self.roots,True)
        self.assertIn(9,c.candidates)
        self.assertFalse(c.groups)
        self.assertEqual(c.savings,0)

    def test_hardlinks(self):
        dest=lib.share(lib.inspect(self.a,"测试"),self.root,lib.STUDIO,True)
        self.assertTrue(dest.samefile(self.a))
        c=lib.scan({**self.roots,"重复目录":dest.parent},True)
        self.assertEqual(len(c.items),3)
        self.assertEqual(c.total,18)
        self.assertEqual(c.savings,9)
        self.assertFalse(c.keeper(next(f for f in c.items if f.path==dest)))

    def test_reparse_point(self):
        from types import SimpleNamespace
        self.assertTrue(lib.linked(SimpleNamespace(st_mode=0,st_file_attributes=0x400)))

    def test_shard(self):
        shard=self.b.rename(self.root/"demo-00001-of-00002.gguf")
        item=lib.inspect(shard,"测试")
        self.assertFalse(item.movable)
        with self.assertRaises(ValueError):
            lib.share(item,self.root,lib.STUDIO,False)

    def test_stale_link_count(self):
        rec=self.record()
        os.link(self.b,self.root/"new.gguf")
        with self.assertRaises(ValueError):
            lib.operate(rec,"hold")
        self.assertTrue(self.b.exists())

    def test_copy(self):
        item=lib.inspect(self.a,"测试")
        dest=lib.share(item,self.root,lib.OLLAMA,False)
        self.assertFalse(dest.samefile(self.a))
        self.assertEqual(dest.read_bytes(),self.a.read_bytes())
        self.assertIn(dest.name,(dest.parent/"Modelfile").read_text())
        with self.assertRaises(FileExistsError):
            lib.share(item,self.root,lib.OLLAMA,False)

    def test_failure(self):
        item=lib.inspect(self.a,"测试")
        with patch("library.core.sha",return_value="wrong"),self.assertRaises(ValueError):
            lib.share(item,self.root,lib.LLAMA,False)
        self.assertEqual(set(self.root.iterdir()),{self.a,self.b})

    def test_invalid_magic(self):
        self.a.write_bytes(b"fake")
        with self.assertRaises(ValueError):
            lib.share(lib.inspect(self.a,"测试"),self.root,lib.LLAMA,True)

    def test_protected(self):
        cache=self.root/"models--demo"/"snapshots"
        cache.mkdir(parents=True)
        path=self.a.rename(cache/self.a.name)
        item=lib.inspect(path,"测试")
        self.assertFalse(item.movable)
        with self.assertRaises(ValueError):
            lib.share(item,self.root,lib.LLAMA,True)
        with self.assertRaises(ValueError):
            lib.share(lib.inspect(self.b,"测试"),cache,lib.LLAMA,False)
        (self.root/"ModelDock.json").write_text("{}")
        self.assertEqual(lib.scan(self.roots,True).savings,0)

    def test_hold_and_restore(self):
        rec=self.record()
        lib.operate(rec,"hold")
        self.assertFalse(self.b.exists())
        self.assertEqual(len(lib.scan(self.roots).items),1)
        self.b.write_bytes(b"new")
        with self.assertRaises(FileExistsError):
            lib.operate(rec,"restore")
        self.assertEqual(self.b.read_bytes(),b"new")
        self.b.rename(self.root/"new")
        lib.operate(rec,"restore")
        self.assertEqual(self.b.read_bytes(),self.a.read_bytes())

    def test_missing_keeper(self):
        rec=self.record()
        lib.operate(rec,"hold")
        self.a.unlink()
        with self.assertRaises((ValueError,OSError)):
            lib.operate(rec,"purge")
        lib.operate(rec,"restore")
        self.assertTrue(self.b.exists())

    def test_changed_keeper(self):
        rec=self.record()
        lib.operate(rec,"hold")
        self.a.write_bytes(b"GGUF-fake")
        with self.assertRaises(ValueError):
            lib.operate(rec,"purge")
        self.assertTrue(lib.location(rec).exists())

    def test_changed_duplicate(self):
        rec=self.record()
        self.b.write_bytes(b"GGUF-fake")
        with self.assertRaises(ValueError):
            lib.operate(rec,"hold")
        self.assertTrue(self.b.exists())

    def test_purge(self):
        rec=self.record()
        lib.operate(rec,"hold")
        lib.operate(rec,"purge")
        self.assertEqual(list(self.root.iterdir()),[self.a])

    def test_cancel(self):
        with self.assertRaises(ValueError):
            lib.scan(self.roots,True,stop=lambda:True)

    def test_symlink(self):
        try:
            (self.root/"link.gguf").symlink_to(self.a)
        except OSError:
            self.skipTest("symlinks unavailable")
        if not (self.root/"link.gguf").is_symlink():
            self.skipTest("host did not create a symbolic link")
        catalog=lib.scan(self.roots)
        self.assertEqual(len(catalog.items),2)
        self.assertTrue(catalog.warnings)

    @unittest.skipUnless(os.getenv("DISPLAY") or os.name=="nt","requires display")
    def test_ui(self):
        from app import Dock
        from metrics import History
        self.addCleanup(gc.collect)
        with patch("dashboard.metrics.History",side_effect=lambda:History(":memory:")):
            w=Dock()
        def finish():
            start=time.monotonic()
            while (w.busy or w.lib_timer) and time.monotonic()-start<10:
                w.update()
                time.sleep(.015)
            self.assertFalse(w.busy)
        try:
            with patch("library.defaults",return_value=self.roots),patch("library_ui.messagebox.askyesno",return_value=True):
                w.page(2)
                finish()
                self.assertEqual(len(w.lib_rows),2)
                w.scan_library(True)
                finish()
                self.assertEqual(w.lib_filter.get(),"内容重复")
                w.lib_table.selection_set(next(iter(w.lib_rows)))
                w.clean_file("hold")
                finish()
                w.switch_list("隔离区")
                self.assertEqual(len(w.lib_rows),1)
                w.lib_table.selection_set(next(iter(w.lib_rows)))
                w.clean_file("restore")
                finish()
                self.assertEqual(len(w.lib_rows),2)
        finally:
            w.close()
