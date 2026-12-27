"""Install only the pinned base tokenizer needed to verify UNSAID training IDs."""
from pathlib import Path
import sys,time,requests

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'after'))
from weights import download

def fetch(m):
    if m not in ('H','R'):raise ValueError(m)
    repo,base,_,rev,_=download.sources[m]
    repo+=base
    meta=download.meta(repo,rev)
    d=download.root/(m+'0')
    d.mkdir(exist_ok=True,parents=True)
    files=['config.json','tokenizer.json','tokenizer_config.json']
    files.extend(k for k in ('tokenizer.model','special_tokens_map.json') if k in meta)
    for name in files:
        target=d/name
        if download.valid(target,meta[name]):continue
        temp=d/(name+'.part')
        for attempt in range(4):
            try:
                with requests.get(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',
                                  timeout=90,stream=True) as response:
                    response.raise_for_status()
                    with temp.open('wb') as output:
                        for part in response.iter_content(1<<20):output.write(part)
                if download.valid(temp,meta[name]):
                    temp.replace(target)
                    break
            except requests.RequestException:
                pass
            time.sleep(2**attempt)
        else:raise RuntimeError(f'could not verify {m}0/{name}')
    print('verified base tokenizer',m,rev,len(files),flush=True)

if __name__=='__main__':fetch(sys.argv[1])
