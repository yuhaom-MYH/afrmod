import pickle,numpy as np,collections,json,glob,os,re
A=pickle.load(open('/private/tmp/claude-501/s/542943575725/scratchpad/work/all.pkl','rb'))
T4=2.7764451052;np.set_printoptions(precision=3,suppress=True,linewidth=200)
print(collections.Counter(k.split('/')[0] for k in A))
# settings uniformity
ig={'output_dir','condition','perm_index','gamma','reg_coeff','seed','base_model_dir','code_commit','perm_dir','run_name'}
for d in ['grid_search','decomp_primary','decomp_early','decomp_lambda','decomp_gamma','decomp_class']:
    v=collections.defaultdict(collections.Counter)
    for k,(m,D) in A.items():
        if k.startswith(d+'/'):
            for a,b in D.items():
                if a not in ig:v[a][str(b)]+=1
            assert len(m)==501 and 500 in m,k
            assert D['base_model_dir'].rstrip('/').endswith(f"cosine_80_{D['seed']}"),k
    print(d,{a:dict(b) for a,b in v.items() if len(b)>1} , {a:list(b)[0] for a,b in v.items()} if d in('grid_search','decomp_gamma') else '')
V=lambda m:np.array([m[e]['val_worst_accuracy'] for e in range(1,501)])*100
Te=lambda m,k='test_worst_accuracy':np.array([m[e][k] for e in range(1,501)])*100
# recompute wga from groups
bad=0
for k,(m,D) in A.items():
    if re.match(r'(cosine_)?80_',k): continue
    for p in('val','test'):
        r=m[max(m)]
        if abs(min(r[f'{p}_accuracy_{i}_0'] for i in range(4))-r[f'{p}_worst_accuracy'])>1e-12: bad+=1
print('wga mismatch',bad)
# grid selection
G={}
for k,(m,D) in A.items():
    if k.startswith('grid_search/'): G[D['seed'],D['gamma'],D['reg_coeff']]=m
for mode in('fixed','early'):
  for lamset in((0,.1,.2,.3,.4),(0,.1,.2,.3)):
    res=[]
    for s in range(5):
        c=[]
        for (ss,g,l),m in G.items():
            if ss!=s or l not in lamset: continue
            v=V(m);e=499 if mode=='fixed' else int(v.argmax())
            c.append((-round(v[e],9),g,l,e+1,Te(m)[e],Te(m,'test_mean_accuracy')[e]))
        c.sort();b=c[0];ties=[x for x in c if x[0]==b[0]]
        res.append(b[4]);print(mode,lamset[-1],s,b,'nties',len(ties),'tie test range',min(x[4] for x in ties),max(x[4] for x in ties),'oracle-test best',max(x[4] for x in c))
    print('  ->',np.mean(res),np.std(res,ddof=1))
for p in('afr_','cosine_afr_'):
    r=[];q=[];h=[]
    for s in range(5):
        m,D=A[f'{p}{s}'];v=V(m);r.append(Te(m)[-1]);q.append(Te(m)[v.argmax()]);h.append((D['gamma'],D['reg_coeff'],D.get('base_model_dir')))
    print(p,h[0],'fixed',np.round(r,2),np.mean(r),np.std(r,ddof=1),'es',np.round(q,2),np.mean(q),np.std(q,ddof=1))
erm=[[A[f'{p}{s}'][0][0] for s in range(5)] for p in('afr_','cosine_afr_')]
for p,x in zip(('const','cos'),erm): 
    w=[100*r['test_worst_accuracy'] for r in x];print('ERM epoch0',p,np.round(w,2),np.mean(w),np.std(w,ddof=1),'mean',np.mean([100*r['test_mean_accuracy'] for r in x]),'groups',np.round([[100*r[f'test_accuracy_{i}_0'] for i in range(4)] for r in x],1).tolist())
erm=np.array([100*r['test_worst_accuracy'] for r in erm[1]])
def ci(d,name):
    d=np.asarray(d);n=len(d);from math import sqrt
    t={5:T4,4:3.1824463}[n];h=t*d.std(ddof=1)/sqrt(n)
    print(f'{name:14s} {np.round(d,2)} mean {d.mean():.3f} sd {d.std(ddof=1):.3f} CI [{d.mean()-h:.2f},{d.mean()+h:.2f}]')
C=['cb','wg','wh','afr','oracle']
def table(get):
    R={c:np.array([get(s,c,None) for s in range(5)]) for c in C}
    W=np.array([[get(s,'wgs',k) for k in range(10)] for s in range(5)]);R['wgs']=W.mean(1);return R,W
def cons(R):
    ci(R['wg']-R['cb'],'WG-CB');ci(R['afr']-R['wg'],'AFR-WG');ci(R['afr']-R['wgs'],'AFR-WGS');ci(R['wgs']-R['wg'],'WGS-WG');ci(R['wh']-R['cb'],'WH-CB');ci(R['afr']-R['wg']-R['wh']+R['cb'],'INT');ci(R['afr']-R['cb'],'AFR-CB');ci(R['afr']-R['oracle'],'AFR-Oracle*');ci(R['wg']-R['oracle'],'WG-Oracle*');ci(R['oracle']-R['cb'],'Oracle-CB*')
    ci(np.delete(R['afr']-R['wg'],3),'AFR-WG no s3')
def pr(metric,early=False,dirs='decomp_primary'):
    def g(s,c,k):
        m=A[f"{dirs}/seed{s}_{c}"+(f'_k{k}' if k is not None else '')][0]
        return Te(m,metric)[V(m).argmax() if early else 499]
    return g
R,W=table(pr('test_worst_accuracy'));print({k:(round(v.mean(),3),round(v.std(ddof=1),3)) for k,v in R.items()});cons(R)
print('WGS within-seed sd',W.std(1,ddof=1),'min',W.min(1),'max',W.max(1))
ci(R['cb']-erm,'CB-ERM');ci(R['afr']-erm,'AFR-ERM')
Rc=np.array([Te(A[f'decomp_class/seed{s}_wc'][0])[-1] for s in range(5)]);print('WC',Rc,Rc.mean(),Rc.std(ddof=1));ci(Rc-R['cb'],'WC-CB');ci(R['wg']-Rc,'WG-WC')
print('--- mean acc');Rm,_=table(pr('test_mean_accuracy'));print({k:(round(v.mean(),3),round(v.std(ddof=1),3)) for k,v in Rm.items()});cons(Rm)
print('--- early same');Re,_=table(pr('test_worst_accuracy',True));cons(Re)
print('early dirs',sorted({re.sub('_(wgs_k.|[a-z]+)$','',k.split('/')[1]) for k in A if k.startswith('decomp_early')}),[ (k,A[k][1]['gamma'],A[k][1]['reg_coeff']) for k in A if k.startswith('decomp_early') and k.endswith('afr')])
pickle.dump((R,Re,Rc,erm),open('/private/tmp/claude-501/s/542943575725/scratchpad/work/r.pkl','wb'))
for g in range(4):
    print('G',g,{c:np.round([Te(A[f'decomp_primary/seed{s}_{c}'][0],f'test_accuracy_{g}_0')[-1] for s in range(5)],1).tolist() for c in C},'wc',np.round([Te(A[f'decomp_class/seed{s}_wc'][0],f'test_accuracy_{g}_0')[-1] for s in range(5)],1).tolist())
