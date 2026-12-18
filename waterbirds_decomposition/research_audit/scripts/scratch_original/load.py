import pickle,glob,os,re,json,sys
R='/Users/fujimotodai/ml-projects/afr_jetstream_backup/logs/waterbirds'
out={}
keep=('test_accuracy_0_0','test_accuracy_1_0','test_accuracy_2_0','test_accuracy_3_0','test_mean_accuracy','test_worst_accuracy','val_accuracy_0_0','val_accuracy_1_0','val_accuracy_2_0','val_accuracy_3_0','val_worst_accuracy','val_mean_accuracy','train_accuracy_0_0','train_accuracy_1_0','train_accuracy_2_0','train_accuracy_3_0','train_worst_accuracy')
for d in ['decomp_primary','decomp_early','decomp_lambda','decomp_gamma','decomp_class','decomp_validation','grid_search']+[f'{p}{i}' for p in('afr_','cosine_afr_','80_','cosine_80_') for i in range(5)]+['search','cache_audit.35p8gE']:
    for m in sorted(glob.glob(f'{R}/{d}/**/metrics.pkl',recursive=True)):
        run=os.path.dirname(os.path.relpath(m,R))
        M=pickle.load(open(m,'rb')); D=pickle.load(open(os.path.join(os.path.dirname(m),'defaults.pkl'),'rb'))
        out[run]=({e:{k:v for k,v in r.items() if k in keep or re.fullmatch(r'w\d',k)} for e,r in M.items()},D if isinstance(D,dict) else vars(D))
pickle.dump(out,open(sys.argv[1],'wb'))
print(len(out))
