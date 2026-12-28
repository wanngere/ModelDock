from dataclasses import asdict
from pathlib import Path
import gc
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import portable as p
from engines import OLLAMA,STUDIO,LLAMA,PORTS
from scheduler import Policy


def settings(base=2048):
    return {"ports":dict(PORTS),"policy":asdict(Policy(base=base))}


class PackageTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
        self.models=self.root/"模型"
        self.models.mkdir()
        self.weight=self.models/"demo.gguf"
        self.weight.write_bytes(b"GGUF-test")

    def build(self):
        return p.make_package(self.root,p.sources({LLAMA:self.models}),settings(),{})

    def apply(self,pkg,mode="native",old=None):
        return p.install(self.root,pkg,mode,old or settings(512),p.load_index(pkg)[0])

    def test_portable(self):
        config=self.root/"preset.yaml"
        config.write_text("top_k: 2")
        extra=self.root/"runtime.msi"
        extra.write_bytes(b"fixture")
        exe=Path("dist/ModelDock.exe").resolve()
        if not exe.exists():
            exe=self.root/"app.exe"
            exe.write_bytes(b"fixture")
        items=p.sources({LLAMA:self.models},[config],[extra],exe)
        pkg=p.make_package(self.root,items,settings(),{})
        cur,saved,new=self.apply(pkg,STUDIO)
        self.assertEqual(new,settings())
        self.assertEqual(p.core.sha(cur/"ModelDock.exe"),p.core.sha(exe))
        self.assertEqual((cur/"config/preset.yaml").read_bytes(),config.read_bytes())
        self.assertTrue((cur/"installers/runtime.msi").exists())
        self.assertEqual(next((cur/"lmstudio").rglob("*.gguf")).read_bytes(),self.weight.read_bytes())
        cur,other,restored=p.rollback(self.root,saved.name,new)
        self.assertEqual(restored,settings(512))
        self.assertFalse((cur/"lmstudio").exists())
        self.assertEqual(p.rollback(self.root,other.name,restored)[2],new)

    def test_ollama(self):
        blobs=self.root/"blobs"
        blobs.mkdir()
        def layer(data,kind):
            import hashlib
            sha=hashlib.sha256(data).hexdigest()
            (blobs/("sha256-"+sha)).write_bytes(data)
            return dict(digest="sha256:"+sha,size=len(data),mediaType="application/vnd.ollama.image."+kind)
        manifest=self.root/"manifests/registry.ollama.ai/library/demo/latest"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps(dict(config=layer(b"{}","config"),
             layers=[layer(b"GGUF-main","model"),layer(b"GGUF-other","projector")])))
        pkg=p.make_package(self.root,p.sources({OLLAMA:self.root}),settings(),{})
        cur,_,_=self.apply(pkg)
        self.assertEqual(p.core.assets(cur/"ollama",verify=True)[0],["demo:latest"])
        cur,saved,_=self.apply(pkg,LLAMA)
        self.assertEqual([x.read_bytes() for x in cur.rglob("*.gguf")],[b"GGUF-main"])
        p.rollback(self.root,saved.name,settings())
        self.assertTrue((cur/"ollama").exists())

    def test_recipes(self):
        pkg=self.build()
        cur,_,_=self.apply(pkg,OLLAMA)
        self.assertEqual(next(cur.rglob("Modelfile")).read_text(),"FROM ./model.gguf\n")

    def test_safetensors(self):
        self.weight.rename(self.models/"demo.safetensors")
        (self.models/"config.json").write_text("{}")
        pkg=p.make_package(self.root,p.sources({STUDIO:self.models}),settings(),{})
        self.assertTrue((self.apply(pkg)[0]/"lmstudio/config.json").exists())
        with self.assertRaises(ValueError):
            self.apply(pkg,LLAMA)

    def test_invalid(self):
        for rel in ("config/../x","config/NUL","config/x:y","/x","config/a\\b"):
            with self.assertRaises(ValueError):
                p.safe(rel)
        f=self.root/"demo.json"
        f.write_text('{"api_key":"test"}')
        with self.assertRaises(ValueError):
            p.sources({},[f])
        pkg=self.build()
        meta,items=p.load_index(pkg)
        meta["files"]*=2
        (pkg/p.INDEX).write_text(json.dumps(meta))
        with self.assertRaises(ValueError):
            p.load_index(pkg)

    def test_integrity(self):
        pkg=self.build()
        cur,_,_=self.apply(pkg)
        (pkg/"llama/demo.gguf").write_bytes(b"GGUF-fail")
        with self.assertRaises(ValueError):
            self.apply(pkg)
        self.assertEqual((cur/"llama/demo.gguf").read_bytes(),self.weight.read_bytes())
        self.assertEqual(len(p.versions(self.root)),1)

    def test_latest_within_one_second(self):
        from datetime import datetime
        from types import SimpleNamespace
        pkg=self.build()
        with patch("portable.datetime.datetime") as clock, patch("portable.uuid.uuid4") as uid:
            clock.now.side_effect=[datetime(2026,1,1,12,0,0,n) for n in range(12)]
            uid.side_effect=[SimpleNamespace(hex=f"{999999-i}") for i in range(12)]
            self.apply(pkg)
            cur,last,_=self.apply(pkg,STUDIO)
        version=p.versions(self.root)[0]
        self.assertEqual(version,last.name)
        p.rollback(self.root,version,settings())
        self.assertTrue((cur/"llama/demo.gguf").is_file())

    def test_rename_failure(self):
        pkg=self.build()
        cur,_,_=self.apply(pkg)
        rename=Path.rename
        def broken(path,target):
            if path.name.startswith(".md-stage-"):
                raise PermissionError("locked")
            return rename(path,target)
        with patch.object(Path,"rename",broken),self.assertRaises(PermissionError):
            self.apply(pkg,STUDIO)
        p.load_index(cur,True)
        self.apply(pkg,STUDIO)

    def test_check(self):
        with patch.object(p.Client,"call",side_effect=ConnectionError):
            result=p.dependencies(PORTS,self.root)
        self.assertIn("可用空间",result)
        self.assertTrue(all("不可用" in result[b] for b in PORTS))

    @unittest.skipUnless(os.getenv("DISPLAY") or os.name=="nt","requires display")
    def test_ui(self):
        from app import Dock
        from metrics import History
        self.addCleanup(gc.collect)
        with patch("dashboard.metrics.History",side_effect=lambda:History(":memory:")):
            w=Dock()
        try:
            w.page(5)
            w.destination.set(str(self.root))
            new=settings()
            new["ports"][OLLAMA]=15432
            w.activated((self.root,self.models,new))
            self.assertEqual(w.server_ports(),new["ports"])
            self.assertEqual(w.policy.base,2048)
            w.ports[OLLAMA].set("12345")
            w.init_migration()
            self.assertEqual(w.server_ports(),new["ports"])
        finally:
            w.close()
