import sys;sys.argv=['x']
import io,contextlib
src=open('/private/tmp/claude-501/s/542943575725/scratchpad/work/an.py').read().split('# recompute wga')[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
import csv
R0='/Users/fujimotodai/ml-projects/afr_jetstream_backup/logs/waterbirds/'
def ci(d):
    d=np.asarray(d);h=T4*d.std(ddof=1)/5**.5;return f'{d.mean():6.2f} sd{d.std(ddof=1):5.2f} [{d.mean()-h:6.2f},{d.mean()+h:6.2f}]'+('*' if abs(d.mean())>h else '')+('=' if abs(d.mean())+h<2 else '')
def cons(R):
    return {'WG-CB':R['wg']-R['cb'],'AFR-WG':R['afr']-R['wg'],'AFR-WGS':R['afr']-R['wgs'],'WGS-WG':R['wgs']-R['wg'],'WH-CB':R['wh']-R['cb'],'INT':R['afr']-R['wg']-R['wh']+R['cb']}
I={}
for k,(m,D) in A.items():
    if k.startswith('decomp_') and 'condition' in D and not k.startswith(('decomp_early','decomp_val')):
        I.setdefault((D['seed'],D['gamma'],D['reg_coeff'],D['condition'],D['perm_index']),[]).append((k,m))
# duplicates determinism
nd=0;bad=0
for k,(m,D) in A.items():
    if k.startswith('decomp') and D.get('condition')=='afr':
        gk=f"grid_search/cosine_seed{D['seed']}_g{D['gamma']:.1f}_l{D['reg_coeff']:.1f}"
        if gk in A:
            nd+=1; bad+=not(np.array_equal(V(m),V(A[gk][0])) and np.array_equal(Te(m),Te(A[gk][0])))
print('decomp AFR vs official grid trajectories: n',nd,'mismatch',bad)
print('cache audit fresh==cached',np.array_equal(Te(A['cache_audit.35p8gE/fresh'][0]),Te(A['cache_audit.35p8gE/cached'][0])))
hp={0:(6.,0.),1:(9.,.1),2:(5.,0.),3:(6.5,.1),4:(7.,0.)}
# lambda
sel={}
R={}
for c in('afr','cb','wg','wh','oracle','wgs'):
    r=[]
    for s in range(5):
        best=None
        for l in(0.,.1,.2,.3,.4):
            ks=range(10) if c=='wgs' else [None]
            ms=[[x for x in I[s,hp[s][0],l,c,k] if x[0].startswith(('decomp_lambda','decomp_primary'))][0][1] for k in ks]
            v=np.mean([V(m)[-1] for m in ms]);t=np.mean([Te(m)[-1] for m in ms])
            if best is None or v>best[0]+1e-9:best=(v,l,t)
        sel[c,s]=best[1];r.append(best[2])
    R[c]=np.array(r)
print('lambda sel',{c:[sel[c,s] for s in range(5)] for c in R});print({c:round(v.mean(),2) for c,v in R.items()})
for n,d in cons(R).items():print('lam',n,ci(d),d.round(2))
# early retuned
R={}
for c in('afr','cb','wg','wh','oracle','wgs'):
    r=[]
    for s in range(5):
        base='decomp_early' if s in(2,3) else 'decomp_primary'
        ks=range(10) if c=='wgs' else [None]
        ms=[A[f'{base}/seed{s}_{c}'+(f'_k{k}' if k is not None else '')][0] for k in ks]
        r.append(np.mean([Te(m)[V(m).argmax()] for m in ms]))
    R[c]=np.array(r)
for n,d in cons(R).items():print('early-retuned',n,ci(d),d.round(2))
ep=collections.defaultdict(list)
for k,(m,D) in A.items():
    if k.startswith('decomp_primary'):ep[D['condition']].append(int(V(m).argmax())+1)
print('ES epochs',{k:(sorted(v)) for k,v in ep.items()})
# gamma
print('GAMMA');H={}
for g in(0.,2.,4.,6.,8.,10.,14.,20.):
    def get(s,c,k):
        if c in('cb','oracle'):return Te(A[f'decomp_primary/seed{s}_{c}'][0])[-1]
        return Te(I[s,g,hp[s][1],c,k][0][1])[-1]
    R={c:np.array([get(s,c,None) for s in range(5)]) for c in('cb','wg','wh','afr','oracle')};R['wgs']=np.array([np.mean([get(s,'wgs',k) for k in range(5)]) for s in range(5)])
    print(g,{c:round(v.mean(),1) for c,v in R.items()});
    for n,d in cons(R).items():
        if g:print('   ',n,ci(d),d.round(1))
    print('    seed3',{c:round(v[3],1) for c,v in R.items()})
# drift: WGA at 100..500
for c in('cb','wg','wh','afr','oracle'):
    print('traj',c,[[round(Te(A[f'decomp_primary/seed{s}_{c}'][0])[e-1],1) for e in(1,50,100,200,300,400,500)] for s in range(5)])
for c in('wh','afr','wg'):
    m=A[f'decomp_primary/seed3_{c}'][0]
    print('s3',c)
    for e in(1,10,25,50,100,200,300,400,500):print('  ',e,[ [round(100*m[e][f'{p}_accuracy_{i}_0'],1) for i in range(4)] for p in('train','val','test')])
print('WH seed3 by gamma',{g:round(Te(I[3,g,.1,'wh',None][0][1])[-1],1) for g in(2.,4.,6.,6.5,8.,10.,14.,20.)},'by lam',{l:round(Te(I[3,6.5,l,'wh',None][0][1])[-1],1) for l in(0.,.1,.2,.3,.4)})
for s in range(5):print('WH gamma seed',s,{g:round(Te(I[s,g,hp[s][1],'wh',None][0][1])[-1],1) for g in(2.,4.,6.,8.,10.,14.,20.)})
m=A['decomp_primary/seed3_wh'][0];v=V(m);print('osc s3 wh: last100 test range',Te(m)[-100:].min(),Te(m)[-100:].max(),'best ep',v.argmax()+1,Te(m)[v.argmax()])
print('osc s3 afr',Te(A['decomp_primary/seed3_afr'][0])[-100:].min(),Te(A['decomp_primary/seed3_afr'][0])[-100:].max())
# compare CSV
import math
R={}
for row in csv.DictReader(open(R0+'decomp_primary/all_75_runs.csv')):
    m=A['decomp_primary/'+row['run']][0];assert abs(Te(m)[-1]-float(row['test_wga']))<1e-9 and abs(V(m)[-1]-float(row['val_wga']))<1e-9
print('CSV ok')
n=0
for i in range(5):
    for mtr in('80','cosine_80'):pass
from math import sqrt
try:
    from scipy import stats
    sd=3.427
    for N in(5,10,15,20,25,30,40):
        t=stats.t.ppf(.975,N-1);print(N,'halfwidth',round(t*sd/sqrt(N),2),end='; ')
    d=np.array([3.796,0.893,4.050,-4.435,1.713]);print('p AFR-WG',stats.ttest_1samp(d,0))
except Exception as x:print(x)
