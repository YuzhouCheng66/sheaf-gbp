"""Joint sensing versus fixed-route exact selection on archived signals."""
from itertools import permutations
from pathlib import Path
import json
import os
import numpy as np
import selection as sel
import ports
from real_data import load

def cost_for(tree,n,q):
    masks=sel.cut_sides(n,tree)[1]
    return np.array([sel.tree_extra(q,j,masks) for j in range(1<<n)],dtype=int)

def fit(X,n):
    eigen,vec=np.linalg.eigh(X.T@X/len(X))
    U=vec[:,-2:]*np.sqrt(.9*eigen[-2:])
    H=1.-np.sum(U**2,axis=1)
    J0=np.linalg.inv(U@U.T+np.diag(H))+np.eye(len(H))
    return np.split(U,n),np.split(H,n),J0

def test(name,fold):
    X,_,T,meta=load(name,os.environ['DATA_ROOT'],fold)
    n=len(meta['dims']); d=meta['dims'][0]; full=(1<<n)-1
    U,H,J0=fit(X,n)
    seed=119733+fold+int(name=='sarcos')*1024
    scenarios=np.random.default_rng(seed).uniform(.3,2,size=(256,n))
    rng=np.random.default_rng(seed+100)
    L=len(T)
    x=T.reshape(L,n,d)
    h=x+rng.standard_normal(x.shape)
    alpha=rng.uniform(.3,2.,size=(L,n))
    noise=rng.standard_normal(alpha.shape)/np.sqrt(alpha)
    out={}
    for scenario in ('raw','engineered'):
        a,_=ports.ports(U,H,scenario)
        R=[ports.Site(u,z,b) for u,z,b in zip(U,H,a)]
        Q,_,_=ports.bases(np.stack([e.direction for e in R]))
        q=[len(Q[i]) for i in range(1<<n)]
        base=np.eye(2)+sum(e.K for e in R)
        mu0=np.linalg.slogdet(base)[1]
        Ds=[]
        for i,v in enumerate(R):
            beta=1./(1./scenarios[:,i]+v.a@v.C@v.a)
            Ds.append(beta[:,None,None]*np.outer(v.v,v.v))
        gain=[float(.5*np.mean(np.linalg.slogdet(base+sum(Ds[i] for i in sel.sites(j)))[1]-mu0))
              for j in range(full+1)]
        groups=[sel.components(j,q) for j in range(full+1)]
        price=np.array([(n-1)*q[j]+j.bit_count()-len(groups[j]) for j in range(full+1)])
        path=list(zip(range(n-1),range(1,n)))
        fixed=cost_for(path,n,q)
        stars=[[(j,i) for i in range(n) if i!=j] for j in range(n)]
        starprices=np.array([cost_for(t,n,q) for t in stars])
        # All paths between the original labeled endpoints keep each degree.
        paths=[]
        for inside in permutations(range(1,n-1)):
            order=(0,)+inside+(n-1,)
            paths.append(list(zip(order,order[1:])))
        pathprices=np.array([cost_for(t,n,q) for t in paths])
        families=list(sel.families(full,q))
        scalar=np.sum(x*np.array(a)[None,:,:],axis=-1)+noise
        losses={}
        results=[]
        for k in range(2,n+1):
            b=int(min(price[j] for j in range(full+1) if j.bit_count()==k))
            opt=sel.exact(k,b,price,gain)
            part=sel.partition_greedy(n,k,b,gain,families)
            assert gain[part]+1e-9>=(1-1/np.e)*gain[opt]
            choices={'oracle':opt,'partition':part,'incremental':sel.greedy(0,full,k,gain,price,b),
                     'fixed_path':sel.exact(k,b,fixed,gain),
                     'fixed_star':sel.exact(k,b,starprices[0],gain),
                     'best_star':sel.exact(k,b,starprices.min(0),gain),
                     'degree_path':sel.exact(k,b,pathprices.min(0),gain)}
            rows={}
            for method,mask in choices.items():
                tree=sel.component_tree(n,groups[mask])
                if method=='fixed_path':tree=path
                if method=='fixed_star':tree=stars[0]
                if method=='best_star':tree=stars[int(starprices[:,mask].argmin())]
                if method=='degree_path':tree=paths[int(pathprices[:,mask].argmin())]
                chosen=[i in sel.sites(mask) for i in range(n)]
                plan=ports.Plan([e if on else ports.Site(U[i],H[i],None)
                                 for i,(e,on) in enumerate(zip(R,chosen))],
                                tree,{idx:Q[idx&mask] for idx in Q})
                payload=int(cost_for(tree,n,q)[mask])
                assert payload<=b
                if mask not in losses:
                    # Evaluate every test item using dense batched reference, check
                    # distributed agreement on the first 8 rows of each plan below.
                    e=alpha*np.asarray(chosen)
                    mm=[];vv=[]
                    for pos in range(0,L,128):
                        sl=slice(pos,pos+128)
                        J=np.broadcast_to(J0,(len(x[sl]),n*d,n*d)).copy()
                        for i in sel.sites(mask):
                            blk=slice(i*d,i*d+d)
                            J[:,blk,blk]+=e[sl,i,None,None]*np.outer(a[i],a[i])
                        C=np.linalg.inv(J)
                        info=h[sl]+(scalar[sl]*e[sl])[:,:,None]*np.asarray(a)
                        mm.append(np.einsum('bij,bj->bi',C,info.reshape(-1,n*d)))
                        vv.append(C.diagonal(axis1=1,axis2=2).mean(axis=1))
                    Y=np.vstack(mm)
                    losses[mask]=(np.mean((Y-T)**2,axis=1),float(np.mean(np.concatenate(vv))),Y[:8])
                Lm,V,Y=losses[mask]
                worst=0.
                for ix in range(8):
                    mean,covs,pack=plan.solve(h[ix],alpha[ix],scalar[ix])
                    assert sum(len(v) for v in pack.values())==4*(n-1)+payload
                    mref,vref=ports.reference(J0,h[ix],a,alpha[ix]*np.array(chosen),scalar[ix])
                    worst=max(worst,float(abs(mean-Y[ix]).max()),float(abs(mean-mref).max()),
                              float(abs(covs-vref).max()))
                assert worst<1e-8
                rows[method]=dict(set=list(sel.sites(mask)),tree=tree,extra=payload,nats=gain[mask],
                                  variance=V,mse=float(Lm.mean()),max_error=worst)
            for method,z in rows.items():
                diff=losses[choices[method]][0]-losses[opt][0]
                z['paired_mse_minus_oracle']=float(diff.mean())
                z['paired_mc_se']=float(diff.std(ddof=1)/np.sqrt(L))
            results.append(dict(K=k,b=b,methods=rows))
        out[scenario]=results
    return dict(name=name,fold=fold,seed=seed,test=L,results=out)

if __name__=='__main__':
    for name,k in [('mfeat',6),('sarcos',2)]:
        for fold in range(k):
            print(name,fold,flush=True)
            x=test(name,fold)
            Path('joint_'+name+str(fold)+'.json').write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
