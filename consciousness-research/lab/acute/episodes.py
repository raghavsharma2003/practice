from describe import read,Path,np,sys
def stats(path):
    h,items=read(path)
    for r in items:
        for dose in ['raw','0.03','0.15']:
            part=r[dose]
            def x(k):return np.array(part[k])[:24].reshape(-1,2)
            gain=x('gain')
            i,j=gain.mean(0)
            u,v=x('h2').mean(0)
            yield dict(m=h['model'],rule='/'.join(map(str,r['rule'])),dose=dose,
                self=i,other=j,diff=i-j,hself=u,hother=v,win=x('changed')[:,0].sum(),
                agree=(gain[:,0]>gain[:,1]).sum(),kl=x('kl').mean(),merit=min(i,i-j,u))
if __name__=='__main__':
    for m in sys.argv[1:]:
        rows=list(stats(Path(f'outputs/{m}.screen.txt.gz')))
        for d in ['raw','0.03','0.15']:
            top=sorted([r for r in rows if r['dose']==d],key=lambda r:-r['merit'])
            print(m,d)
            for r in top[:6]:print(r['rule'],*(f"{r[k]:.3f}" for k in ('self','other','diff','hself','hother','win','agree','kl')))
