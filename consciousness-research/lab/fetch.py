"""Download pinned public model files and check content against Hub metadata."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os, requests, hashlib

ROOT = Path(os.environ.get("MODEL_ROOT", "/workspace/models"))
MODELS = {
    "smol": ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2", "12fd25f77366fa6b3b4b768ec3050bf629380bac"),
    "qwen": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", "7ae557604adf67be50417f59c2c2f167def9a775"),
}
def download(key):
    family,kind=key
    repo, base, chat=MODELS[family]
    target=ROOT/f"{family}-{kind}"
    target.mkdir(parents=True,exist_ok=True)
    rev=base
    if kind=="chat":
        repo+="-Instruct"
        rev=chat
    url="https://huggingface.co/"
    res=requests.get(f"{url}api/models/{repo}/revision/{rev}?blobs=true",timeout=45)
    res.raise_for_status()
    meta=res.json()
    assert meta["sha"]==rev
    for f in meta['siblings']:
        name=f['rfilename']
        if name not in ('tokenizer.json','tokenizer_config.json','config.json','model.safetensors','special_tokens_map.json','generation_config.json'):
            continue
        dest=target/name
        if not dest.exists():
            tmp=dest.with_suffix(".part")
            with requests.get(f"{url}{repo}/resolve/{rev}/{name}",stream=True,timeout=90) as r:
                if r.status_code!=200: raise RuntimeError((repo,name,r.status_code))
                with tmp.open('wb') as out:
                    for buf in r.iter_content(2**20): out.write(buf)
        else:
            tmp=dest
        if "lfs" in f:
            with tmp.open('rb') as src:
                assert hashlib.file_digest(src,"sha256").hexdigest()==f['lfs']['sha256']
        else:
            assert hashlib.sha1(f"blob {f['size']}\0".encode()+tmp.read_bytes()).hexdigest()==f['blobId']
        tmp.replace(dest)
    print(key,"verified",flush=True)
if __name__=="__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download,[(m,k) for m in MODELS for k in ('chat','base')]))
