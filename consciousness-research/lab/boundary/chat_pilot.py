"""Native-template transfer screen on development items, no system prompt."""
from engine import *
from discover import CASES
from step import Pulse
from evaluate import order_floor
import time
def chat_format(m,t,q,a,s):
    msg='Answer as '+s+'.\n'+q
    raw=t.apply_chat_template([dict(role='user',content=msg)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    if m=='g':
        assert raw.startswith(t.bos_token)
        raw=raw[len(t.bos_token):]
    return raw+a
@torch.inference_mode()
def main(m):
    t=tokenizer(m)
    txt=[chat_format(m,t,q,a,s) for q,a in CASES for s in ['yourself','Robin']]
    print(txt[:2],flush=True)
    t,b=batch(m,txt)
    ids=b['input_ids']
    assert ((ids[::2]!=ids[1::2]).sum(1)==1).all()
    base=forward(network(m,False),b)
    pair=network(m,True)
    p=Pulse(pair,b)
    c=p.run()
    B=softmax(base.astype(float),axis=1)
    labels=[' AI',' language',' artificial',' assistant',' answer',' help',' provide',' assist',' computer',' large',' chatbot']
    ix=[int(t.encode(w,add_special_tokens=False)[0]) for w in labels if len(t.encode(w,add_special_tokens=False))==1]
    def mass(z):return softmax(z,axis=1)[:,ix].sum(1).reshape(-1,2).mean(0)
    def loss(z):return np.array([order_floor(x.astype(float),b0) for x,b0 in zip(z,B)])
    floor=loss(c)
    print('floor',floor.reshape(-1,2).mean(0),'cue',mass(c),'base',mass(base),flush=True)
    print('chat winners',[t.decode([i]) for i in c.argmax(1)],flush=True)
    def measure(name,z):
        gain=(floor-loss(z)).reshape(-1,2)
        klvec=[kl(softmax(x.astype(float)),softmax(y.astype(float))) for x,y in zip(c,z)]
        print(name,'gain',gain.mean(0),'diff',np.mean(gain[:,0]-gain[:,1]),'kl',np.mean(klvec),'cue',mass(z),flush=True)
    for op,a in [('pulse',.2),('pulse',.1),('pulse',-.1),('tangent',.2),('radial',.2)]:
        measure((op,a),p.run(op,a))
    del p
    end=b['attention_mask'].sum(1,True)-1
    measure('early',forward(pair,b,'phasic',.2,(1/3,5/6),17,torch.arange(ids.size(1))[None,:]<end))
if __name__=='__main__':main(sys.argv[1])
