"""Portable local environments. Packages are passive directories, never scripts."""
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from contextlib import contextmanager
import datetime
import hashlib
import importlib.util
import json
import ntpath
import os
import platform
import re
import shutil
import sys
import tempfile
import uuid

import core
from engines import PORTS, OLLAMA, STUDIO, LLAMA, Client
from scheduler import Policy

VERSION="0.9.2"
FORMAT="ModelDock-1"
INDEX="ModelDock.json"
ROOTS={OLLAMA:"ollama", STUDIO:"lmstudio", LLAMA:"llama"}
ALLOWED={"ollama","lmstudio","llama","config","installers","imports","ModelDock.exe"}
SIDECARS={"config.json","generation_config.json","tokenizer.json","tokenizer_config.json",
          "tokenizer.model","special_tokens_map.json","model.safetensors.index.json",
          "vocab.json","merges.txt","params.json","chat_template.jinja","preprocessor_config.json"}
INSTALLERS={".exe",".msi",".whl",".zip",".msix",".msixbundle",".appx"}
MIB=1024**2


def stamp():
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S_%f")+"-"+uuid.uuid4().hex[:6]


def readable(size):
    return f"{size/1024**3:.2f} GiB" if size>=1024**3 else f"{size/MIB:.2f} MiB"


def reserved(part):
    fn=getattr(ntpath,"isreserved",None)
    return fn(part) if fn else PureWindowsPath(part).is_reserved()


def safe(name):
    if not isinstance(name,str) or not name or len(name)>1024:
        raise ValueError("无效的包内路径")
    parts=name.split("/")
    if parts[0] not in ALLOWED or any(
        not part or part.endswith((" ",".")) or reserved(part) or
        re.search(r'[\\:*?"<>|\x00-\x1f]',part) for part in parts):
        raise ValueError("不兼容的包内路径  "+name)
    return PurePosixPath(name)


def regular(file):
    return file.is_file() and not file.is_symlink() and file.absolute()==file.resolve()


def check_settings(data):
    ports=data["ports"]
    if set(ports)!=set(PORTS) or not all(type(v) is int and 1<=v<=65535 for v in ports.values()) or len(set(ports.values()))!=3:
        raise ValueError("请检查三个后端的端口设置")
    policy=Policy(**data["policy"])
    if (type(policy.base) is not int or not 0<=policy.base<=1048576 or
        type(policy.minutes) is not int or not 1<=policy.minutes<=1440 or
        type(policy.pressure_only) is not bool or not isinstance(policy.budgets,dict) or
        not isinstance(policy.protected,list) or not all(isinstance(v,str) for v in policy.protected)
        or not all(isinstance(k,str) and type(v) is int and 0<v<=1048576 for k,v in policy.budgets.items())):
        raise ValueError("调度规则无效")
    return {"ports":ports,"policy":asdict(policy)}


def dependencies(ports, destination=None):
    result={"系统":platform.system()+" "+platform.release()+" / "+platform.machine(),
            "ModelDock":VERSION,"Python":platform.python_version()+(" 内置" if getattr(sys,"frozen",False) else ""),
            "NVIDIA":"可用" if shutil.which("nvidia-smi") else "未找到 nvidia-smi，显存功能受限"}
    for mod in ("tkinter","psutil","pystray","PIL"):
        result[mod]="可用" if importlib.util.find_spec(mod) else "未发现"
    for name,tool in [(OLLAMA,"ollama"),(STUDIO,"lms"),(LLAMA,"llama-server")]:
        client=Client(name,ports[name])
        hint="命令可用" if shutil.which(tool) else "PATH 未发现命令"
        try:
            if name==OLLAMA:
                info="版本 "+str(client.call("/api/version")["version"])
            else:
                info=f"在线，{len(client.models())} 项"
            result[name]=f"{ports[name]}  {info}，{hint}"
        except Exception as exc:
            result[name]=f"{ports[name]}  接口不可用 ({type(exc).__name__})，{hint}"
    if destination:
        result["可用空间"]=readable(shutil.disk_usage(destination).free)
    return result


@dataclass(frozen=True)
class Source:
    key: str
    path: Path
    size: int
    modified: int
    expected: str=""


def sources(folders,configs=(),extras=(),exe=None):
    result=[]
    keys=set()
    def add(file,name,expected=""):
        safe(name)
        if name.casefold() in keys or not regular(file):
            raise ValueError("同名、链接或不可用的文件  "+name)
        stat=file.stat()
        keys.add(name.casefold())
        result.append(Source(name,file,stat.st_size,stat.st_mtime_ns,expected))
    for backend,folder in folders.items():
        root=Path(folder).resolve()
        if not root.is_dir():
            raise ValueError(f"{backend} 目录不存在  {root}")
        prefix=ROOTS[backend]+"/"
        if backend==OLLAMA:
            _,files=core.assets(root)
            for f,digest in files.items():
                add(f,prefix+f.relative_to(root).as_posix(),digest)
        else:
            weights=[f for f in root.rglob("*") if f.is_file() and
                     (f.suffix.lower()==".gguf" or backend==STUDIO and f.suffix.lower()==".safetensors")]
            if not weights:
                raise ValueError(f"{backend} 未找到支持的模型权重")
            for f in weights:
                add(f,prefix+f.relative_to(root).as_posix())
            for directory in {f.parent for f in weights}:
                for f in directory.iterdir():
                    if f.name in SIDECARS:
                        add(f,prefix+f.relative_to(root).as_posix())
    for f in map(Path,configs):
        if f.suffix.lower() not in (".json",".ini",".toml",".yaml",".yml") and f.name.lower()!="modelfile":
            raise ValueError("不支持的配置格式  "+f.name)
        if f.stat().st_size>16*MIB:
            raise ValueError("配置文件过大  "+f.name)
        raw=f.read_bytes().decode("utf-8-sig")
        if re.search(r'(?i)(api[_-]?key|access[_-]?token|secret|password|authorization|bearer\s+|private.key|credentials?)',raw):
            raise ValueError("配置可能含凭证，已停止。请先脱敏  "+f.name)
        add(f,"config/"+f.name)
    for f in map(Path,extras):
        if f.suffix.lower() not in INSTALLERS:
            raise ValueError("不支持的附件类型  "+f.name)
        add(f,"installers/"+f.name)
    if exe:
        add(Path(exe).resolve(),"ModelDock.exe")
    return result


def unique(items):
    result={}
    for item in items:
        key=safe(item.key).as_posix().casefold()
        if key in result:
            raise ValueError("重复路径  "+key)
        result[key]=item
    return list(result.values())


def checked_copy(items,stage,progress=lambda *args:None):
    items=unique(items)
    total=sum(i.size for i in items)
    if total+8*MIB>shutil.disk_usage(stage).free:
        raise ValueError(f"空间不足，需要至少 {readable(total+8*MIB)}")
    records=[]
    done=0
    for item in items:
        dest=stage/safe(item.key)
        dest.parent.mkdir(exist_ok=True,parents=True)
        if not regular(item.path) or item.path.stat().st_mtime_ns!=item.modified:
            raise ValueError("源文件已变更，请重新预览  "+item.key)
        digest=hashlib.sha256()
        with item.path.open("rb") as src,dest.open("xb") as out:
            for chunk in iter(lambda:src.read(4*MIB),b""):
                digest.update(chunk)
                out.write(chunk)
                done+=len(chunk)
                progress(done,total,item.key)
        value=digest.hexdigest()
        if dest.stat().st_size!=item.size or item.path.stat().st_mtime_ns!=item.modified or (
                item.expected and value!=item.expected) or core.sha(dest)!=value:
            raise ValueError("文件发生变化或校验失败  "+item.key)
        records.append({"path":item.key,"size":item.size,"sha256":value})
    return records


def write_index(path,settings,report,records):
    meta={"format":FORMAT,"created":stamp(),"settings":check_settings(settings),
          "dependencies":report,"files":records}
    data=json.dumps(meta,ensure_ascii=False,indent=2).encode()
    if len(data)>32*MIB:
        raise ValueError("清单超过 32 MiB")
    (path/INDEX).write_bytes(data)
    return meta


def load_index(folder,verify=False):
    folder=Path(folder).resolve()
    f=folder/INDEX
    if not regular(f) or f.stat().st_size>32*MIB:
        raise ValueError("未找到有效的 ModelDock.json")
    data=json.loads(f.read_bytes())
    if data.get("format")!=FORMAT or not isinstance(data["files"],list):
        raise ValueError("无法识别环境包格式")
    data["settings"]=check_settings(data["settings"])
    result=[]
    for item in data["files"]:
        rel=safe(item["path"])
        file=folder/rel
        if (not regular(file) or file.stat().st_size!=item["size"] or
            not re.fullmatch("[a-f0-9]{64}",item["sha256"]) or (verify and core.sha(file)!=item["sha256"])):
            raise ValueError("缺失、链接或校验失败  "+str(rel))
        result.append(Source(str(rel),file,item["size"],file.stat().st_mtime_ns,item["sha256"]))
    return data,unique(result)


def make_package(parent,items,settings,report,progress=lambda *a:None):
    parent=Path(parent).resolve()
    dest=parent/("ModelDock-offline-"+stamp())
    stage=Path(tempfile.mkdtemp(prefix=".md-build-",dir=parent))
    try:
        records=checked_copy(items,stage,progress)
        write_index(stage,settings,report,records)
        (stage/"START.txt").write_text(
            "仅使用可信来源。运行 ModelDock.exe（源码版需自备程序），打开迁移复现，"
            "选择本文件所在目录和独立目标目录，预览后安装。第三方组件不会自动执行。"
            "模型使用时请遵守相应许可证。",encoding="utf-8-sig")
        stage.rename(dest)
    except Exception:
        shutil.rmtree(stage,ignore_errors=True)
        raise
    return dest


def convert(items,mode):
    if mode=="native":
        return items
    result=[]
    seen=set()
    main_layers=set()
    for entry in items:
        if entry.key.startswith("ollama/manifests/"):
            if entry.size>16*MIB:
                raise ValueError("模型清单过大")
            for layer in json.loads(entry.path.read_bytes())["layers"]:
                if layer.get("mediaType")=="application/vnd.ollama.image.model":
                    main_layers.add(layer["digest"].replace(":","-"))
    for item in items:
        key=item.key
        if not key.startswith(("lmstudio/","llama/","ollama/")):
            result.append(item)
            continue
        if key.startswith("ollama/"):
            if not key.startswith("ollama/blobs/") or item.path.name not in main_layers:
                continue
        elif not key.lower().endswith(".gguf") or re.search(r"-\d+-of-\d+\.gguf$",key,re.I) or item.path.name.lower().startswith("mmproj"):
            continue
        with item.path.open("rb") as f:
            if f.read(4)!=b"GGUF":
                continue
        if item.expected in seen:
            continue
        seen.add(item.expected)
        stem=re.sub("[^a-z0-9_-]+","-",item.path.stem.lower())[:65].strip("-") or "model"
        model=stem.removesuffix("-"+item.expected[:10])+"-"+item.expected[:10]
        if mode==STUDIO:
            path=f"lmstudio/ModelDock/{model}/{model}.gguf"
        elif mode==LLAMA:
            path=f"llama/{model}.gguf"
        elif mode==OLLAMA:
            path=f"imports/{model}/model.gguf"
        else:
            raise ValueError("目标后端无效")
        result.append(Source(path,item.path,item.size,item.modified,item.expected))
    if not seen:
        raise ValueError("未找到 GGUF 文件，无法跨后端导入。可选择原样恢复。")
    return result


def recipes(stage,records):
    for item in list(records):
        if item["path"].startswith("imports/") and item["path"].endswith("/model.gguf"):
            rel=str(PurePosixPath(item["path"]).parent/"Modelfile")
            f=stage/rel
            with f.open("xb") as out:
                out.write(b"FROM ./model.gguf\n")
            records.append({"path":rel,"size":f.stat().st_size,"sha256":core.sha(f)})


def workspace(parent):
    base=Path(parent).resolve()/"ModelDock-Workspace"
    if base.exists() and base.resolve()!=base:
        raise ValueError("工作区不能为链接")
    return base


@contextmanager
def locked(base):
    base.mkdir(exist_ok=True)
    lock=base/".switching"
    try:
        lock.mkdir()
    except FileExistsError:
        raise ValueError("工作区正在切换或上次异常中止，请检查 .switching 和 versions 目录")
    try:
        versions=base/"versions"
        versions.mkdir(exist_ok=True)
        if versions.resolve()!=versions:
            raise ValueError("版本目录不能为链接")
        yield
    finally:
        lock.rmdir()


def switch(base,new,previous_settings):
    # Both paths are on the same filesystem. Restore the original name on failure.
    current=base/"current"
    saved=base/"versions"/stamp()
    if current.is_symlink():
        raise ValueError("当前环境不能是链接")
    existed=current.exists()
    if existed:
        if current.resolve()!=current:
            raise ValueError("当前环境不能是链接")
        load_index(current)
        current.rename(saved)
    else:
        saved.mkdir()
        write_index(saved,previous_settings,{"说明":"首次安装前的 ModelDock 配置"},[])
    sidecar=saved.with_suffix(".settings.json")
    try:
        with sidecar.open("x",encoding="utf8") as out:
            json.dump(check_settings(previous_settings),out)
        new.rename(current)
    except Exception:
        if existed:
            saved.rename(current)
        else:
            shutil.rmtree(saved)
        raise
    return current,saved


def install(parent,source,mode,previous_settings,expected,progress=lambda *a:None):
    base=workspace(parent)
    source=Path(source).resolve()
    if source.is_relative_to(base) or base.is_relative_to(source):
        raise ValueError("离线包和目标工作区不能互相嵌套")
    with locked(base):
        meta,items=load_index(source)
        if meta!=expected:
            raise ValueError("清单已变化，请重新预览")
        stage=Path(tempfile.mkdtemp(dir=base,prefix=".md-stage-"))
        try:
            if mode!="native":
                load_index(source,True)
            records=checked_copy(convert(items,mode),stage,progress)
            if mode==OLLAMA:
                recipes(stage,records)
            if (stage/"ollama").exists():
                core.assets(stage/"ollama",verify=True)
            write_index(stage,meta["settings"],meta["dependencies"],records)
            current,saved=switch(base,stage,previous_settings)
        except Exception:
            shutil.rmtree(stage,ignore_errors=True)
            raise
    return current,saved,meta["settings"]


def versions(parent):
    base=workspace(parent)
    return sorted([d.name for d in (base/"versions").glob("*") if d.is_dir() and
        re.fullmatch(r"\d{8}-\d{6}(?:_\d{6})?-[a-f0-9]{6}",d.name) and (d/INDEX).is_file()],reverse=True)


def rollback(parent,version,previous_settings):
    base=workspace(parent)
    with locked(base):
        if version not in versions(parent):
            raise ValueError("未找到该版本")
        old=base/"versions"/version
        if old.resolve()!=old:
            raise ValueError("不能回滚到链接")
        meta,_=load_index(old,True)
        f=old.with_suffix(".settings.json")
        if not regular(f):
            raise ValueError("缺少历史配置")
        settings=check_settings(json.loads(f.read_bytes()))
        current,saved=switch(base,old,previous_settings)
        try:
            f.unlink()
        except OSError:
            pass
    return current,saved,settings
