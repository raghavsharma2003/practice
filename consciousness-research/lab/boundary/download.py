"""Pinned weight-only checkpoint fetch. Compare Gemma tensors to upstream digests."""
import hashlib,requests,os,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
root=Path(os.getenv('PAIRS','/workspace/pairs'))
sources={
 'g':('unsloth/gemma-3-1b-','pt','it','34a98bf3eaecc08c699516f625eb5e56e4c5d99d','5b11413a10db4e486ef16a20101fd028f8f2499c'),
 'q':('Qwen/Qwen3.5-2B','-Base','','b1485b2fa6dfa1287294f269f5fb618e03d52d7c','15852e8c16360a2fea060d615a32b45270f8a8fc'),
 's':('Qwen/Qwen3.5-0.8B','-Base','','dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68','2fc06364715b967f1860aea9cf38778875588b17'),
 'G':('unsloth/gemma-3-4b-','pt','it','52aba93981c6ad7712b030eb6dd496ece1d279d6','bf46152c47f5dd20b896357cb51abc4c03b8ee8c'),
}
def meta(repo,rev):
    r=requests.get('https://huggingface.co/api/models/'+repo+'/revision/'+rev+'?blobs=true',timeout=45)
    r.raise_for_status()
    assert r.json()['sha']==rev
    return {f['rfilename']:f for f in r.json()['siblings']}
def valid(path,f):
    if not path.exists() or path.stat().st_size!=f['size']:return False
    if 'lfs' in f:
        with path.open('rb') as fi:return hashlib.file_digest(fi,'sha256').hexdigest()==f['lfs']['sha256']
    return hashlib.sha1(f"blob {f['size']}\0".encode()+path.read_bytes()).hexdigest()==f['blobId']
def fetch(code):
    m,i=code[0],int(code[1])
    source=sources[m]
    repo,rev=source[0]+source[1+i],source[3+i]
    fs=meta(repo,rev)
    if m in 'gGH':
        refs={'H':['295efb63d01a7017928f273a94ebb86105c9526f','96b6f1eccf38110c56df3a15bffe176da04bfd80'],
              'g':['fcf18a2a879aab110ca39f8bffbccd5d49d8eb29','dcc83ea841ab6100d6b47a070329e1ba4cf78752'],
              'G':['cc012e0a6d0787b4adcc0fa2c4da74402494554d','093f9f388b31de276ce2de164bdc2081324b9767']}
        ref=meta(repo.replace('unsloth','google'),refs[m][i])
        for name in fs:
            if name.endswith('safetensors'):assert fs[name]['lfs']['sha256']==ref[name]['lfs']['sha256']
    dest=root/code
    dest.mkdir(exist_ok=True,parents=True)
    for name,f in sorted(fs.items(),key=lambda x:x[1]['size']):
        if '/' in name or not (name in ['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','tokenizer.model','model.safetensors.index.json'] or name.endswith('.safetensors')):continue
        path=dest/name
        if valid(path,f):continue
        partial=dest/(name+'.part')
        url=f'https://huggingface.co/{repo}/resolve/{rev}/{name}'
        for tries in range(4):
            offset=partial.stat().st_size if partial.exists() else 0
            try:
                with requests.get(url,stream=True,timeout=120,headers={'Range':f'bytes={offset}-'} if offset else {}) as r:
                    if r.status_code not in (200,206):print(code,name,r.status_code,flush=True);time.sleep(2);continue
                    if r.status_code==206:assert r.headers['Content-Range'].startswith(f'bytes {offset}-')
                    with partial.open('ab' if r.status_code==206 else 'wb') as fo:
                        for b in r.iter_content(2**20):fo.write(b)
                if valid(partial,f):break
            except requests.RequestException as ex:print(code,name,type(ex).__name__,flush=True)
        assert valid(partial,f),(name,code)
        partial.replace(path)
        print(code,name,f['size'],flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,sys.argv[1:]))
