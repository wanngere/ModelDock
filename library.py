"""Read-only discovery and explicitly confirmed single-file operations."""
from collections import defaultdict
from dataclasses import dataclass, field, replace
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import uuid

import core
from engines import STUDIO, LLAMA, OLLAMA

EXT={".gguf",".safetensors",".onnx",".ckpt",".pt",".pth",".bin"}
BLOB=re.compile(r"(?:sha256-)?[0-9a-f]{40,64}",re.I)
SHARD=re.compile(r"-\d+-of-\d+\.",re.I)
HOLD=".modeldock-hold-"


def defaults():
    roots=dict(core.ROOTS)
    roots[LLAMA]=Path(os.getenv("LLAMA_ARG_MODELS_DIR") or core.HOME/"llama.cpp/models")
    roots["LM Studio 新目录"]=core.HOME/".lmstudio/hub/models"
    return roots


def size(n):
    if n<1024:
        return f"{n} B"
    for unit in ("KiB","MiB","GiB","TiB"):
        n/=1024
        if n<1024 or unit=="TiB":
            return f"{n:.2f} {unit}"


def guarded(path):
    parts=[s.lower() for s in path.parts]
    if any(s in ("blobs","snapshots",".ollama","huggingface","modeldock-workspace",
                 "restored-models","manifests") or s.startswith(("models--","modeldock-offline-",
                 "modeldock-backup",".md-stage-",".md-build-")) for s in parts):
        return True
    if any(path.is_relative_to(core.ROOTS[k].absolute()) for k in (OLLAMA,"Hugging Face") if k in core.ROOTS):
        return True
    return any((p/"ModelDock.json").exists() or (p/"environment.json").exists() for p in path.parents)


def linked(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info,"st_file_attributes",0)&0x400)


def plain(path):
    path=Path(path)
    for p in (path,*path.parents):
        if linked(p.lstat()):
            raise ValueError(f"跳过链接或重解析点   {p}")
    if path.resolve(strict=True)!=path.absolute():
        raise ValueError("路径已变化，请重新扫描")
    return path


@dataclass(frozen=True)
class Item:
    path: Path
    platform: str
    length: int
    modified: int
    device: int
    inode: int
    links: int
    protected: bool
    digest: str=""

    @property
    def identity(self):
        return (self.device,self.inode or str(self.path))

    @property
    def movable(self):
        return (not self.protected and self.inode and self.links==1 and
                self.path.suffix.lower() in (".gguf",".safetensors") and
                not SHARD.search(self.path.name))


def inspect(path,platform):
    info=path.stat()
    if not stat.S_ISREG(info.st_mode) or linked(info):
        raise ValueError("仅支持普通文件")
    return Item(path,platform,info.st_size,info.st_mtime_ns,info.st_dev,info.st_ino,
                info.st_nlink,guarded(path) or bool(BLOB.fullmatch(path.name)))


def check(item):
    plain(item.path)
    now=inspect(item.path,item.platform)
    if (now.identity,now.length,now.modified)!=(item.identity,item.length,item.modified):
        raise ValueError(f"文件已改变，请重新扫描   {item.path}")
    return now


def hash_item(item,progress=lambda msg:None,stop=lambda:False):
    check(item)
    digest=hashlib.sha256()
    done=0
    with item.path.open("rb") as src:
        for block in iter(lambda:src.read(4*core.MB),b""):
            if stop():
                raise ValueError("已取消查重，未改动文件。")
            digest.update(block)
            done+=len(block)
            progress(f"校验 {done/max(1,item.length):.0%}    {item.path.name}")
    check(item)
    value=digest.hexdigest()
    if done!=item.length or item.digest and value!=item.digest:
        raise ValueError("内容校验失败，已停止操作。")
    return value


@dataclass
class Catalog:
    items: list=field(default_factory=list)
    warnings: list=field(default_factory=list)
    missing: list=field(default_factory=list)
    groups: dict=field(default_factory=dict)
    candidates: set=field(default_factory=set)
    total: int=0
    savings: int=0

    def keeper(self,item):
        if not item.movable or not item.digest:
            return None
        peers=[f for f in self.groups.get(item.digest,[]) if f.identity!=item.identity]
        return next(iter(sorted(peers,key=lambda f:(f.movable,f.platform))),None)


def scan(roots,deep=False,progress=lambda msg:None,stop=lambda:False):
    result=Catalog()
    paths=set()
    sizes=defaultdict(dict)
    ignored=set()
    def error(exc):
        result.warnings.append(str(exc))
    for name,root in roots.items():
        root=Path(root).absolute()
        if not root.is_dir():
            result.missing.append(str(root))
            continue
        try:
            plain(root)
        except (OSError,ValueError) as exc:
            error(exc)
            continue
        for folder,dirs,files in os.walk(root,onerror=error,followlinks=False):
            if stop():
                raise ValueError("扫描已取消")
            folder=Path(folder)
            for d in dirs[:]:
                try:
                    if linked((folder/d).lstat()):
                        dirs.remove(d)
                        ignored.add(folder/d)
                except OSError as exc:
                    dirs.remove(d)
                    error(exc)
            for file in files:
                if stop():
                    raise ValueError("扫描已取消")
                p=folder/file
                if p in paths or (p.suffix.lower() not in EXT and not BLOB.fullmatch(file)):
                    continue
                try:
                    if linked(p.lstat()):
                        ignored.add(p)
                        continue
                    row=inspect(p,name)
                    if not row.length or (BLOB.fullmatch(file) and row.length<core.MB):
                        continue
                    paths.add(p)
                    sizes[row.length][row.identity]=row
                    result.items.append(row)
                    if len(paths)%50==0:
                        progress(f"已发现 {len(paths)} 个模型路径")
                except (OSError,ValueError) as exc:
                    error(exc)
    if ignored:
        result.warnings.append(f"已跳过 {len(ignored)} 个链接或重解析点")
    hashes={}
    for length,unique in sizes.items():
        result.total+=length*len(unique)
        if len(unique)<2:
            continue
        result.candidates.add(length)
        if deep:
            for key,item in unique.items():
                try:
                    hashes[key]=hash_item(item,progress,stop)
                except (OSError,ValueError) as exc:
                    if stop():
                        raise
                    error(exc)
    groups=defaultdict(list)
    for i,item in enumerate(result.items):
        if item.identity in hashes:
            item=replace(item,digest=hashes[item.identity])
            result.items[i]=item
            groups[item.digest].append(item)
    for digest,rows in groups.items():
        count=len({r.identity for r in rows})
        if count>1:
            result.groups[digest]=rows
            result.savings+=min(count-1,sum(bool(r.movable) for r in rows))*rows[0].length
    result.items.sort(key=lambda f:(f.digest not in result.groups,-f.length,f.digest,str(f.path)))
    return result


def move_new(source,target):
    if os.name=="nt":
        source.rename(target)  # Windows rejects an existing destination.
    else:
        os.link(source,target,follow_symlinks=False)
        source.unlink()


def share(item,root,backend,hardlink,progress=lambda msg:None):
    current=check(item)
    root=plain(Path(root).absolute())
    if not root.is_dir() or guarded(root/"model.gguf"):
        raise ValueError("请选择普通模型目录，不能写入缓存或迁移包。")
    if SHARD.search(item.path.name) or item.path.name.lower().startswith("mmproj"):
        raise ValueError("暂不共享分片或独立视觉投影文件。")
    with item.path.open("rb") as f:
        if f.read(4)!=b"GGUF":
            raise ValueError("仅支持带 GGUF 文件头的单文件模型。")
    if hardlink and (current.protected or root.stat().st_dev!=item.device):
        raise ValueError("受保护来源或跨盘共享请选择校验复制。")
    digest=hash_item(item,progress)
    stem=re.sub("[^a-z0-9_-]+","-",item.path.stem.lower()).strip("-")[:48] or "model"
    slug=stem.removesuffix("-"+digest[:10])+"-"+digest[:10]
    if backend==STUDIO:
        folder=root/"ModelDock"/slug
    elif backend in (LLAMA,OLLAMA):
        folder=root/slug
    else:
        raise ValueError("不支持的目标")
    if backend==STUDIO:
        folder.parent.mkdir(exist_ok=True)
        plain(folder.parent)
    folder.mkdir()
    dest=folder/(slug+".gguf")
    created=None
    try:
        if hardlink:
            check(item)
            os.link(item.path,dest)
            created=dest.stat()
            if not dest.samefile(item.path):
                raise ValueError("硬链接创建失败")
        else:
            if shutil.disk_usage(folder).free<item.length:
                raise ValueError("空间不足")
            with item.path.open("rb") as src,dest.open("xb") as out:
                created=dest.stat()
                shutil.copyfileobj(src,out,4*core.MB)
        if core.sha(dest)!=digest:
            raise ValueError("共享校验失败")
        check(item)
        if backend==OLLAMA:
            with (folder/"Modelfile").open("x",encoding="utf8") as out:
                out.write(f"FROM ./{dest.name}\n")
    except Exception:
        try:
            if created and os.path.samestat(created,dest.lstat()):
                dest.unlink()
            folder.rmdir()
        except OSError:
            pass
        raise
    return dest


def plan(item,keeper):
    if (not keeper or not item.movable or not item.digest or item.digest!=keeper.digest
            or item.identity==keeper.identity or item.path==keeper.path):
        raise ValueError("只能隔离已有独立保留副本的已验证重复模型。")
    return {"source":str(item.path),"keeper":str(keeper.path),"digest":item.digest,
            "length":item.length,"id":uuid.uuid4().hex,"device":item.device,"inode":item.inode,
            "modified":item.modified}


def location(record):
    if not re.fullmatch("[a-f0-9]{32}",record["id"]):
        raise ValueError("隔离记录无效")
    return Path(record["source"]).with_name(HOLD+record["id"])


def operate(record,action,progress=lambda msg:None):
    source=Path(record["source"])
    held=location(record)
    target=source if action=="hold" else held
    original=inspect(plain(target),"隔离")
    expected=(record["device"],record["inode"],record["modified"],record["length"])
    if (original.device,original.inode,original.modified,original.length)!=expected or original.links!=1:
        raise ValueError("原文件标识、时间或链接数变化，已停止。")
    item=replace(original,path=source,digest=record["digest"])
    if not item.movable or guarded(source) or not re.fullmatch("[0-9a-f]{64}",item.digest):
        raise ValueError("该路径受保护或记录无效。")
    hash_item(replace(item,path=target),progress)
    if action=="restore":
        move_new(held,source)
        return
    peer=inspect(plain(Path(record["keeper"])),"保留")
    if peer.identity==item.identity or peer.length!=item.length or hash_item(peer,progress)!=item.digest:
        raise ValueError("保留副本已变化，已阻止清理。请恢复原文件。")
    if check(original).links!=1 or check(peer).identity==item.identity:
        raise ValueError("文件状态变化，已停止。")
    if action=="hold":
        move_new(source,held)
    elif action=="purge":
        held.unlink()
    else:
        raise ValueError("未知操作")
