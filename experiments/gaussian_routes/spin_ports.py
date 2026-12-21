"""Support-aware messages. All likelihoods are Gaussian, latent prior is binary.
Compare exact conditional moments to a moment-matched Gaussian, using identical h.
Raw matrices and their quotient are both propagated to every receiver.
"""
from itertools import product
import json
import numpy as np

def transfer(nodes, vectors, weights, basis):
    # Directed path, sum known terms only at readout.
    n,T,r=vectors.shape
    decoded=np.zeros_like(weights)
    ans=np.zeros_like(vectors)
    length=0
    for order in [list(range(n)),list(reversed(range(n)))]:
        f=np.zeros((T,r))
        M=np.zeros((T,weights.shape[-1]))
        for j,i in enumerate(order):
            ans[i]+=f
            decoded[i]+=M
            if j==n-1:
                break
            B=basis[tuple(order[:j+1])]
            f=f+vectors[i]
            wire=(M+weights[i])@B
            M=wire@B.T
            length+=r+wire.shape[-1]
    return ans+vectors,decoded+weights,length

def code(W):
    n=len(W)
    bases={}
    for seq in [list(range(n)),list(reversed(range(n)))]:
        for j in range(1,n):
            A=W[seq[:j]]
            _,s,V=np.linalg.svd(A,full_matrices=False)
            bases[tuple(seq[:j])]=V[s>1.e-10].T
    return bases

def evaluate(kind,seed=91912,T=2048):
    rng=np.random.default_rng(seed)
    n,r=8,3
    U=np.eye(r)
    a=np.array([U[i%r] for i in range(n)])
    if kind=='mixed':
        a[1::2]+=np.roll(a[1::2],1,axis=1)
        a/=np.linalg.norm(a,axis=1,keepdims=True)
    # z Rademacher independent, x_i=z+N(0,I/2), P=I/4.
    z=rng.choice([-1.,1.],size=(T,r))
    x=z[None,:,:]+np.sqrt(.5)*rng.normal(size=(n,T,r))
    h=x/4+.5*rng.normal(size=x.shape)
    alpha=rng.uniform(.25,2.,size=(n,T))
    obs=np.einsum('ntd,nd->nt',x,a)+rng.normal(size=(n,T))/np.sqrt(alpha)
    C=1./2.25
    B=2*C
    beta=1/(1/alpha+C)
    v=B*a
    f=B*h+beta[:,:,None]*v[:,None,:]*(obs-C*np.einsum('ntd,nd->nt',h,a))[:,:,None]
    W=np.einsum('ni,nj->nij',v,v)
    diag=(2.-4*C)*n
    allstates=np.array(list(product([-1.,1.],repeat=r)))
    def posterior(t,M):
        logits=t@allstates.T-.5*np.einsum('si,tij,sj->ts',allstates,M,allstates)
        w=np.exp(logits-logits.max(axis=1)[:,None])
        w/=w.sum(axis=1,keepdims=True)
        return w@allstates,np.einsum('ts,si,sj->tij',w,allstates,allstates)
    # Independent likelihood reference from noisy h/P and scalar observation
    # conditional on each discrete z. Relative scores omit constants.
    log=np.zeros((T,len(allstates)))
    for i in range(n):
        # h/P has noise variance 4.5. Condition on h/P to predict scalar.
        log-=np.sum((4*h[i,:,None,:]-allstates)**2,axis=2)/9.
        log-=.5*beta[i,:,None]*(obs[i,:,None]-(C*h[i]@a[i])[:,None]
                                    -B*(allstates@a[i]))**2
    post=np.exp(log-log.max(1)[:,None])
    post/=post.sum(1)[:,None]
    ref=post@allstates
    second=np.einsum('ts,si,sj->tij',post,allstates,allstates)
    costs={};errors={}
    for tag in ['full','quotient']:
        mats=W.copy()
        if tag=='quotient':
            mats[:,np.arange(r),np.arange(r)]=0.
        flat=mats.reshape(n,r*r)
        u,delta,cost=transfer(n,f,beta[:,:,None]*flat[:,None,:],code(flat))
        costs[tag]=cost
        errors[tag]=0.
        for i in range(n):
            M=delta[i].reshape(T,r,r)
            m,A=posterior(u[i],M)
            errors[tag]=max(errors[tag],float(np.max(abs(m-ref))),float(np.max(abs(A-second))))
        assert errors[tag]<1.e-9
    # A Gaussian latent requires diagonal precision even though a spin does not.
    J=(1+diag)*np.eye(r)[None,:,:]+np.einsum('nt,nij->tij',beta,W)
    hsum=f.sum(axis=0)
    g=np.einsum('tij,tj->ti',np.linalg.inv(J),hsum)
    gap=((g-ref)**2).mean(axis=1)
    return dict(case=kind,sites=n,r=r,draws=T,seed=seed,traffic=costs,max_moment_error=errors,
                bayes_risk=float(np.mean(1.-ref**2)),matched_gaussian_excess=float(gap.mean()),
                se=float(gap.std(ddof=1)/np.sqrt(T)))
if __name__=='__main__':
    print(json.dumps([evaluate(k) for k in ('axis','mixed')],indent=2,allow_nan=False))
