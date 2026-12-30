"""W+/W- splitting of the ETH curve vs L, lambda=1.25.
Definition = csb_dials.analyze 'dome splitting' (paired per k, central bins, mean |bin-mean diff|)."""
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]     # path bootstrap, see code/repo_paths.py
sys.path[:0] = [str(CODE), str(CODE / "fibonacci")]
from repo_paths import DATA_DIR, OUT_DIR, WORK_DIR, workdir  # noqa: E402
FIB = str(DATA_DIR / "fibonacci") + "/"          # stored Fibonacci-chain data of the data tree
workdir()                                       # scratch files (Wtau caches, pickles) go to WORK_DIR
import sys, re, glob, numpy as np
np.seterr(divide='ignore')   # log of zero in the debiased fits gives nan, as in the saved output
from eth_plots import load_run
from eth_fir_load import fir_untw_runs
D=FIB
runs={}
for L in range(16,25,2): runs[L]=load_run(D+f'eth_untw_L{L}_lam1.25.npz')
for (L,l),r in fir_untw_runs().items(): runs[L]=r
phi=(1+5**.5)/2
def split(run,obs,nbmax=10):
    byk={}
    for lab,b in run.items():
        m=re.match(r'k(\d+)W([+-])',lab); byk.setdefault(int(m.group(1)),{})[m.group(2)]=(b['E'],b[obs]['diag'])
    ds=[];sd=[];pm=[];perk={}
    for k,two in sorted(byk.items()):
        if len(two)<2: continue
        (Ep,dp),(Em,dm)=two['+'],two['-']
        lo=max(Ep.min(),Em.min());hi=min(Ep.max(),Em.max())
        nb=max(4,min(nbmax,min(len(dp),len(dm))//8))
        edges=np.linspace(lo,hi,nb+1)
        for bi in range(nb//4,nb-nb//4):
            a=dp[(np.digitize(Ep,edges)-1)==bi];c=dm[(np.digitize(Em,edges)-1)==bi]
            if len(a)>5 and len(c)>5:
                ds.append((k,a.mean()-c.mean()))
                # noise floor of the difference of means
                sd.append(np.sqrt(a.var(ddof=1)/len(a)+c.var(ddof=1)/len(c)))
    return ds,sd
def pooled_mean(run,obs):
    # central 50% of each block (the code's win), pooled mean of diag for W+ vs W-, normalised per block
    out={'+':[],'-':[]}
    for lab,b in run.items():
        s=lab[-1]; n=len(b['E']); lo,hi=int(.25*n),int(.75*n)
        out[s].append(b[obs]['diag'][lo:hi])
    return np.concatenate(out['+']).mean()-np.concatenate(out['-']).mean(), \
        np.hypot(np.concatenate(out['+']).std()/np.sqrt(sum(map(len,out['+']))),np.concatenate(out['-']).std()/np.sqrt(sum(map(len,out['-']))))
rng=np.random.default_rng(1)
res={}
for obs in ['j','eps','c2']:
    print('== obs',obs)
    for L in sorted(runs):
        ds,sd=split(runs[L],obs)
        k=np.array([x[0] for x in ds]);v=np.array([x[1] for x in ds]);sd=np.array(sd)
        A=np.abs(v)
        # code def: mean|d|; error: bootstrap over k
        ks=np.unique(k)
        bs=[]
        for _ in range(400):
            sel=rng.choice(ks,len(ks));idx=np.concatenate([np.where(k==q)[0] for q in sel]);bs.append(np.abs(v[idx]).mean())
        # noise-aware: rms of signed d minus noise var
        rms=np.sqrt(max((v**2).mean()-(sd**2).mean(),0))
        pm,pme=pooled_mean(runs[L],obs)
        res[(obs,L)]=(A.mean(),np.std(bs),len(v),np.sqrt((v**2).mean()),rms,np.sqrt((sd**2).mean()),pm,pme)
        print(L,'mean|d|=%.4g +- %.2g (n=%d) rms=%.4g noise=%.4g debiased_rms=%.4g | pooled diff=%.4g +- %.2g'%(A.mean(),np.std(bs),len(v),np.sqrt((v**2).mean()),np.sqrt((sd**2).mean()),rms,pm,pme))
import pickle;pickle.dump(res,open('item1_res.pkl','wb'))
def fit(obs,col,Ls,errcol=None):
    x=np.array(Ls,float);y=np.log([res[(obs,L)][col] for L in Ls])
    if errcol is not None: w=np.array([res[(obs,L)][errcol]/res[(obs,L)][col] for L in Ls])
    else: w=np.ones(len(Ls))
    p,cov=np.polyfit(x,y,1,w=1/w,cov='unscaled') if errcol is not None else np.polyfit(x,y,1,cov=True)
    return -p[0]/np.log(phi),np.sqrt(cov[0,0])/np.log(phi)
Ls=sorted(runs)
print('\nFITS a in phi^{-aL}')
for obs in ['j','eps','c2']:
    for name,col,ec in [('mean|d| (code def), weighted by bootstrap',0,1),('mean|d| unweighted',0,None),('rms signed d',3,None),('debiased rms',4,None),('|pooled diff|',6,None)]:
        for rng_ in [Ls,[l for l in Ls if l>=18],[l for l in Ls if l<=24],[l for l in Ls if l>=20]]:
            try:
                if col==6:
                    for L in rng_: pass
                    x=np.array(rng_,float);y=np.log([abs(res[(obs,L)][6]) for L in rng_]);p,cov=np.polyfit(x,y,1,cov=True);a,e=-p[0]/np.log(phi),np.sqrt(cov[0,0])/np.log(phi)
                else: a,e=fit(obs,col,rng_,ec)
                print(obs,name,'L=%d-%d'%(rng_[0],rng_[-1]),'a=%.3f +- %.3f'%(a,e))
            except Exception as ex: print(obs,name,rng_,'fail',ex)
