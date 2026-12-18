import torch,json,glob,os,hashlib,pickle,numpy as np,collections,datetime
R='/Users/fujimotodai/ml-projects/afr_jetstream_backup/logs/waterbirds'
np.set_printoptions(precision=4,suppress=True,linewidth=200)
st=collections.Counter();mx=collections.defaultdict(float);perms={};P={};sha=collections.defaultdict(set);ver=set();commits=collections.Counter()
PW={}
for f in sorted(glob.glob(R+'/decomp_*/*/weight_vectors.pt')):
    if 'interrupted' in f: continue
    d=os.path.dirname(f);D=json.load(open(d+'/weight_diagnostics.json'));w=torch.load(f,map_location='cpu',weights_only=True)
    c=D['condition'];s=D['seed'];a=w['afr_weights'].double();cb=w['cb_weights'].double();g=w['groups'];y=w['targets'];t=w['training_weights'].double()
    nm=f[len(R)+1:].split('/');PW[nm[0],nm[1]]=(t.numpy(),g.numpy(),D)
    if c=='afr':e=a
    elif c=='cb':e=cb
    else:
        e=torch.zeros_like(a)
        for q in range(4):
            m=g==q
            if c=='wg':e[m]=a[m].sum()/m.sum()
            if c=='wh':e[m]=a[m]/a[m].sum()*cb[m].sum()
            if c=='oracle':e[m]=.25/m.sum()
        if c=='wc':
            for q in range(2): m=y==q;e[m]=a[m].sum()/m.sum()
        if c=='wgs':
            p=w['permutation'];e=a[p];assert torch.equal(g[p],g) and len(set(p.tolist()))==959
            k=D['perm_index'];h=hashlib.sha256(p.numpy().tobytes()).hexdigest();perms.setdefault((s,k),set()).add(h)
            J=json.load(open(f'{R}/decomp_permutations/seed{s}_k{k}.json'));assert J['indices']==p.tolist() and J['perm_seed']==1000*s+k
    mx[c]=max(mx[c],((t-e).abs()/e.clamp_min(1e-300)).max().item());st[nm[0],c]+=1
    assert torch.equal((g//2),y);assert abs(t.sum()-1)<1e-6
    assert torch.equal(w['afr_weights'],w['official_inline_reference'])
    for k in('cache_sha256','checkpoint_sha256','sample_order_fingerprint'):sha[k,s].add(D[k])
    ver.add((D['torch_version'],D['train_decomp_sha256'][:8],D['weights_code_sha256'][:8]));commits[nm[0],D['code_commit'][:8]]+=1
    mf=pickle.load(open(d+'/defaults.pkl','rb'));mf=mf if isinstance(mf,dict) else vars(mf);assert mf['gamma']==D['gamma'] and mf['reg_coeff']==D['lambda'] and mf['condition']==c
    P[s,D['gamma']]=w['afr_weights'].double()
print(st);print('max rel err',dict(mx));print('perm hashes unique',all(len(v)==1 for v in perms.values()),len(perms));print('sha uniq',{k:len(v) for k,v in sha.items()});print(ver,commits)
# across seeds same D_RW composition; infer p_true
for s in range(5):
    cbw=P[s,0.0];r2=torch.log(P[s,2.0]/cbw);r4=torch.log(P[s,4.0]/cbw);pt=-(r4-r2)/2  # up to const
    r20=torch.log(P[s,20.0]/cbw);err=0
    for G in(6.,8.,10.,14.,20.):
        z=cbw*torch.exp(-G*pt);z/=z.sum();err=max(err,((z-P[s,G])/P[s,G]).abs().max().item())
    print('seed',s,'exp-form consistency max rel err',round(err,5))
print('gamma0:',all((np.allclose(PW['decomp_gamma',k][0],PW['decomp_primary',f'seed{k[4]}_cb'][0],rtol=1e-6,atol=0)) for (d,k) in PW if d=='decomp_gamma' and k.endswith('_g0.0')))
def e(x):return x.sum()**2/(x**2).sum()
print('PRIMARY group mass AFR / CB, ESS per group, top1 share, top-10')
for s in range(5):
  for c in('afr','wg','wh','cb'):
    t,g,D=PW['decomp_primary',f'seed{s}_{c}'];print(s,c,'mass',np.array([t[g==q].sum() for q in range(4)]),'ESS',np.array([e(t[g==q]) for q in range(4)]).round(1),'glob',round(e(t),1),'top1ingroup',np.array([t[g==q].max()/t[g==q].sum() for q in range(4)]).round(2),'top10',round(np.sort(t)[-10:].sum(),2),'TVwg-cb',round(D['tv_wg_cb'],3),'TVafr-wg',round(D['tv_afr_wg'],3))
  print('   tv afr-wgs',[round(PW['decomp_primary',f'seed{s}_wgs_k{k}'][2]['tv_afr_wgs'],3) for k in range(10)])
t={}
for d in('decomp_validation','decomp_primary','decomp_early','decomp_lambda','decomp_gamma','decomp_class','grid_search'):
    m=sorted((os.path.getmtime(f),f) for f in glob.glob(f'{R}/{d}/**/metrics.pkl',recursive=True));print(d,datetime.datetime.fromtimestamp(m[0][0]),datetime.datetime.fromtimestamp(m[-1][0]))
