"""Decontextualize keys vs values without any role labels in the operation."""
from pilot import *

def local_lookup(net,ids,cache,first=4,width=2):
    # Replace every long history by its first fixed-length sink and a local window.
    n,t=ids.shape
    a=first+width
    assert t>a
    rows=ids[:,first+1:].unfold(1,width,1)
    prefix=ids[:,:first,None].transpose(1,2).expand(-1,t-a,-1)
    window=torch.cat([prefix,rows],-1).reshape(-1,a)
    pos=torch.arange(a).repeat(t-a,1)
    pos[:,first:]+=torch.arange(1,t-a+1)[:,None]
    flat=torch.cat([window,pos.repeat(n,1)],1)
    v,m=torch.unique(flat,dim=0,return_inverse=True)
    lookup={}
    for chunk in v.split(64):
        result=net(input_ids=chunk[:,:a],position_ids=chunk[:,a:],
                   attention_mask=torch.ones_like(chunk[:,:a]),use_cache=True).cache
        for i,layer in enumerate(result.layers):
            if not hasattr(layer,'keys'):continue
            for part in ('keys','values'):
                z=getattr(layer,part)
                lookup.setdefault((i,part),[]).append(z[:,:,-1].clone())
        del result
    out={}
    for (i,k),pieces in lookup.items():
        target=getattr(cache.layers[i],k)
        alternate=torch.cat(pieces)[m].reshape(n,t-a,*pieces[0].shape[1:]).transpose(1,2)
        out[i,k]=torch.cat([target[:,:,:a],alternate],dim=2)
        assert out[i,k].shape==target.shape
    return out

def change(cache,lookup,kind,amount,lo=0,hi=100):
    tmp=copy.deepcopy(cache)
    for (i,k),alternate in lookup.items():
        if not lo<=i<hi or k[0].upper()!=kind:continue
        x=getattr(tmp.layers[i],k)
        y=torch.lerp(x,alternate,amount)
        setattr(tmp.layers[i],k,y)
    return tmp

def read(pair,b,tmp,k):
    net,head=pair
    end=b['attention_mask'].sum(1)-1-k
    h=net(input_ids=b['input_ids'][:,k:],attention_mask=b['attention_mask'],cache=tmp,use_cache=True).last_hidden_state
    return head(h[range(len(end)),end]).numpy()

@torch.inference_mode()
def test_local(m):
    tok,b,ids,cuts,text=data(m,'plain')
    assert cuts.min()==cuts.max()
    k=int(cuts[0])
    pair=network(m,True)
    x=b['input_ids'][:,:k]
    cache=pair[0](input_ids=x,attention_mask=torch.ones_like(x),use_cache=True).cache
    lookup=local_lookup(pair[0],x,cache)
    print(m,'layers',len(lookup)//2,flush=True)
    def roll(v):
        return np.asarray(v,dtype=float).reshape(2,2,2,2,2).transpose(1,3,0,2,4).reshape(4,-1).mean(1).round(4).tolist()
    for swap in ['K','V','KV']:
        temp=copy.deepcopy(cache)
        exchange(temp,cuts,swap,0,len(cache.layers))
        z=read(pair,b,temp,k)
        tgt,opp=z[np.arange(len(z))[:,None],ids].T
        print('cross',swap,dict(gap=roll(tgt-opp),own=roll(z.argmax(1)==ids[:,0]),other=roll(z.argmax(1)==ids[:,1])),flush=True)
        del temp
    for kind,a in [('',0),('K',1),('V',1),('K',1.5),('V',1.5),('K',.6),('V',.6)]:
        z=read(pair,b,change(cache,lookup,kind,a),k)
        if kind=='':print([tok.decode([j]) for j in z.argmax(1)],flush=True)
        tgt,opp=z[np.arange(len(z))[:,None],ids].T
        p=softmax(z,1)
        print(kind,a,dict(gap=roll(tgt-opp),own=roll(z.argmax(1)==ids[:,0]),other=roll(z.argmax(1)==ids[:,1]),
            selected=roll(p[np.arange(len(p))[:,None],ids].sum(1))),flush=True)

if __name__=='__main__':test_local(sys.argv[1])
