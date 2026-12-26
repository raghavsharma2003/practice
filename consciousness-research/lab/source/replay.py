"""Check against separate, unpadded prefill and sequential decoding. First episode only."""
from pathlib import Path
import sys,json,torch,numpy as np
from pilot import network,tokenizer
from worlds import episode,episodes,instructions

@torch.inference_mode()
def compare(m,folder,dest):
    t=tokenizer(m)
    prompts,queries,ids=episode(t,m,episodes[0],instructions[m])
    net,head=network(m,True)
    out={}
    for kind in ['clean','donor','keys']:
        z=np.load(Path(folder)/m/f'{kind}-0.npy',mmap_mode='r')[0]
        for j in [0,2,7]:
            text=prompts[int(kind=='donor')]
            full=torch.tensor([t.encode(text+queries[j])])
            if kind!='keys':
                vec=net(input_ids=full,use_cache=False).last_hidden_state[:,-1]
            else:
                def memory(seq):
                    return net(input_ids=torch.tensor([t.encode(seq)]),use_cache=True).cache
                a,b=map(memory,prompts)
                for here,there in zip(a.layers,b.layers,strict=True):
                    if getattr(here,'keys',None) is not None:here.keys=there.keys.clone()
                for token in full[:,len(t.encode(text)):].T:
                    state=net(input_ids=token[:,None],cache=a,use_cache=True)
                    a=state.cache
                vec=state.last_hidden_state[:,-1]
            v=head(vec)[0].numpy()
            err=float(abs(v-z[j]).max())
            assert err<.01 and v.argmax()==z[j].argmax()
            assert (v[ids[j][0]]>v[ids[j][1]])==(z[j][ids[j][0]]>z[j][ids[j][1]])
            out[f'{kind}_{j}']=err
    print(m,max(out.values()))
    (Path(dest)/f'{m}.replay.json').write_text(json.dumps(out,indent=1,sort_keys=True)+'\n')
if __name__=='__main__':compare(*sys.argv[1:])
