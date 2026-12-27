"""Fetch third-party input matrices by immutable revision and verify before reading."""
from pathlib import Path
import hashlib,os,requests,sys,time
from concurrent.futures import ThreadPoolExecutor

FILES={
 'H':('neuronpedia/jacobian-lens','d1ea7bb7513efd4bb8469acc2466e2a35c9d9b33',
      'gemma-3-12b-it/jlens/Salesforce-wikitext/gemma-3-12b-it_jacobian_lens.pt',
      1386101167,'5356d210bf8f9495fc83d4a8b65056b6631664a9a258bd332316ea2fd0e5d91a'),
 'R':('bcywinski/jacobian-lens-qwen3.5-9b','3711de15301882c0629970f687192804966840a3',
      'lens_n1000.pt',
      1040196725,'25f7c003432b44f01b94a45a32322a4994186aad9110060a463392806a6525ba')}

def path(m):
    return Path(os.getenv('PAIRS','/workspace/pairs'))/(m+'.jlens.pt')

def valid(m,src):
    if not src.is_file() or src.stat().st_size!=FILES[m][3]:return False
    with src.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==FILES[m][4]

def download(m):
    final=path(m)
    if valid(m,final):return
    repo,rev,name,n,_=FILES[m]
    final.parent.mkdir(exist_ok=True,parents=True)
    url=f'https://huggingface.co/{repo}/resolve/{rev}/{name}'
    stride=16*1024**2
    def chunk(a):
        b=min(a+stride,n)-1
        for j in range(5):
            try:
                with requests.get(url,headers={'Range':f'bytes={a}-{b}'},timeout=(20,120),stream=True) as r:
                    if (r.status_code==206 and r.headers.get('Content-Range')==f'bytes {a}-{b}/{n}'
                        and len(r.content)==b+1-a):
                        return a,r.content
            except requests.RequestException:pass
            time.sleep(2**j)
        raise RuntimeError((m,'download failure',a))
    part=final.with_suffix('.partial')
    def save(a):
        start,data=chunk(a)
        assert os.pwrite(f.fileno(),data,start)==len(data)
    with part.open('wb') as f,ThreadPoolExecutor(4) as pool:list(pool.map(save,range(0,n,stride)))
    if not valid(m,part):raise ValueError('matrix checksum mismatch')
    part.replace(final)
    print('verified',m,n,flush=True)

def load(m):
    import torch
    src=path(m)
    if not valid(m,src):raise ValueError('unverified matrix')
    obj=torch.load(src,map_location='cpu',weights_only=True,mmap=True)
    layers,d,n={'H':(48,3840,844),'R':(32,4096,1000)}[m]
    assert obj['d_model']==d and obj['n_prompts']==n
    assert list(obj['J'])==list(obj['source_layers'])==list(range(layers-1))
    assert all(v.shape==(d,d) and v.dtype==torch.float16 and torch.isfinite(v).all()
               for v in obj['J'].values())
    print(m,layers-1,d,n,'verified maps',flush=True)
    return obj

if __name__=='__main__':
    for m in sys.argv[1:]:
        download(m)
        x=load(m)
        if 'J' in x:
            print([(i,tuple(v.shape),str(v.dtype)) for i,v in list(x['J'].items())[:2]])
