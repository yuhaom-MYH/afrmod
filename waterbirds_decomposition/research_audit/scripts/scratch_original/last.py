import io,contextlib
src=open('/private/tmp/claude-501/s/542943575725/scratchpad/work/rob.py').read().split("# duplicates determinism")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
hp={0:(6.,0.),1:(9.,.1),2:(5.,0.),3:(6.5,.1),4:(7.,0.)}
g=lambda s,c,k='test_worst_accuracy',es=False,d='decomp_primary':(lambda m:Te(m,k)[V(m).argmax() if es else 499])(A[f'{d}/seed{s}_{c}'][0])
f=lambda c,**k:np.array([g(s,c,**k) for s in range(5)])
wc=f('wc',es=True,d='decomp_class');cb=f('cb',es=True);wg=f('wg',es=True)
print('WC early',wc.round(2),'ep',[V(A[f'decomp_class/seed{s}_wc'][0]).argmax()+1 for s in range(5)]);print('WC-CB es',ci(wc-cb));print('WG-WC es',ci(wg-wc))
for q in range(4):
    k=f'test_accuracy_{q}_0';print('G',q,'AFR-WG',ci(f('afr',k=k)-f('wg',k=k)),'| WG-CB',ci(f('wg',k=k)-f('cb',k=k)),'| WC-CB',ci(f('wc',k=k,d='decomp_class')-f('cb',k=k)),'| WGS-WG',ci(np.array([np.mean([g(s,f'wgs_k{j}',k) for j in range(10)]) for s in range(5)])-f('wg',k=k)))
wm=f('wc',k='test_mean_accuracy',d='decomp_class');print('WC mean',wm.mean())
from collections import Counter
for c in('cb','wg','wh','afr','oracle','wc'):
    print(c,'worst group',[int(np.argmin([g(s,c,f'test_accuracy_{q}_0',d='decomp_class' if c=='wc' else 'decomp_primary') for q in range(4)])) for s in range(5)])
print('val-WGA contrast AFR-WG',ci(np.array([V(A[f'decomp_primary/seed{s}_afr'][0])[-1]-V(A[f'decomp_primary/seed{s}_wg'][0])[-1] for s in range(5)])))
# wg with own gamma (val) on sensitivity grid, primary lam
r=[]
for s in range(5):
    b=max((round(V(I[s,x,hp[s][1],'wg',None][0][1])[-1],6),-x) for x in sorted({2.,4.,6.,8.,10.,14.,20.,hp[s][0]}));r.append(Te(I[s,-b[1],hp[s][1],'wg',None][0][1])[-1]);print(s,b,r[-1])
print('WG gamma-retuned(coarse)',np.mean(r),'AFR-WG',ci(f('afr')-np.array(r)))
# split
import csv as C,random
rows=list(C.DictReader(open('/Users/fujimotodai/ml-projects/afr/datasets/waterbirds_official/metadata.csv')))
print(Counter((r['split'],int(r['y'])*2+int(r['place'])) for r in rows))
tr=[r for r in rows if r['split']=='0'];x=np.arange(len(tr));random.seed(21);random.shuffle(x);a=x[:int(len(x)*.8)];b=x[-int(len(x)*.2):]
print(len(a),len(b),len(set(a)&set(b)),len(set(x.tolist())),Counter(int(tr[i]['y'])*2+int(tr[i]['place']) for i in b),Counter(int(tr[i]['y'])*2+int(tr[i]['place']) for i in a))
import torch,json
for s in range(5):
  w=torch.load(R0+f'decomp_gamma/seed{s}_afr_g4.0/weight_vectors.pt',weights_only=True);print('g4 mass',s,[round(w['afr_weights'][w['groups']==q].sum().item(),3) for q in range(4)])
