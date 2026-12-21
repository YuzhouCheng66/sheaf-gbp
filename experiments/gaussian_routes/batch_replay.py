"""Hard budget crossover on SARCOS. No data is used in topology selection."""
from itertools import combinations
from pathlib import Path
import os
import struct
import json
import numpy as np
from real_data import load

SEED=991725
IDX=np.triu_indices(3)
HEADER=struct.Struct('!IIII')
assert HEADER.size==16

def unpack(flat):
    ans=np.empty((len(flat),3,3))
    ans[:,IDX[0],IDX[1]]=ans[:,IDX[1],IDX[0]]=flat
    return ans

def wire(b,X,roles,bits=64,coded=True):
    # Each station currently has a private vector and precision increment.
    # Order: root, three leaves, three relays. Every point receives the sum.
    T=len(b)
    dtype='>f8' if bits==64 else '>f4'
    packets=[]
    def send(q,v,a):
        payload=np.asarray(a,dtype=dtype,order='C')
        data=HEADER.pack(q,v,T,payload.shape[1])+payload.tobytes()
        packets.append(len(data))
        s,t,n,d=HEADER.unpack_from(data)
        assert (s,t,n)==(q,v,T)
        return np.frombuffer(data,dtype=dtype,offset=16).reshape(n,d).astype(float)
    bb=[b[:,j].copy() for j in roles]
    K=[X[:,j].reshape(T,3,2) for j in roles]
    # Leaves use relay pairs (0,1), (0,2), (1,2), respectively.
    parents=[0,0,1]
    P=([],[],[])
    if coded:
        tasks=[[(0,K[1][:,:,0]),(1,K[1][:,:,1])],
               [(0,K[2][:,:,0]-K[2][:,:,1]),(2,K[2][:,:,1])],
               [(1,K[3][:,:,1]-K[3][:,:,0]),(2,K[3][:,:,0])]]
    else:
        tasks=[[(j,K[i+1].reshape(T,6))] for i,j in enumerate(parents)]
    for i,links in enumerate(tasks):
        for j,u in links:
            if j==parents[i]:
                q=send(i+1,j+4,np.column_stack([bb[i+1],u]))
                bb[4+j]+=q[:,:3]
                P[j].append(q[:,3:])
            else:
                P[j].append(send(i+1,j+4,u))
    h=bb[0].copy()
    terms=[]
    for j in range(3):
        u=np.column_stack([bb[4+j],sum(P[j])]) if P[j] else bb[4+j]
        v=send(j+4,0,u)
        h+=v[:,:3]
        if P[j]:
            terms.append(v[:,3:])
    if coded:
        du=np.stack([terms[0]+terms[2],terms[1]+terms[2]],axis=-1).reshape(T,6)
    else:
        du=sum(terms)
    total=np.column_stack([h,K[0].reshape(T,6)+du])
    returned=[total]+[None]*6
    for j in range(3):
        returned[4+j]=send(0,4+j,total)
    for i,j in enumerate(parents):
        returned[i+1]=send(4+j,i+1,returned[4+j])
    assert len(packets)==(15 if coded else 12)
    assert sum(packets)==len(packets)*16+T*(99 if coded else 102)*(bits//8)
    return {roles[i]:value for i,value in enumerate(returned)},sum(packets)

def hull(mask):
    # Root is local bit zero. Relays have no updates. Exhaust all possible
    # connected vertex sets including the required active sites.
    if not mask:
        return 0
    E=[(0,i+4) for i in range(3)]+[(i+1,j+4) for i in range(3)
          for j in range(3) if i+j!=2]
    answers=[]
    for sub in range(128):
        if sub&mask!=mask:continue
        reach=sub&-sub
        for _ in range(7):
            for i,j in E:
                e=(1<<i)|(1<<j)
                if e&sub==e and reach&e:reach|=e
        if reach==sub:answers.append(sub.bit_count()-1)
    return min(answers)

# Vector payload always costs 36. Each precision unit here is 6 doubles.
PRICES=np.array([6+hull(i) if i else 0 for i in range(16)])
assert PRICES[15]==11

def policies(V):
    # Exactly B decisions. Unused credits are allowed.
    out={}
    bmax=128
    v=np.zeros((bmax+1,11*bmax+1))
    choices=np.zeros(v.shape,dtype=int)
    for b in range(1,bmax+1):
        curr=v[b]
        curr.fill(np.inf)
        for m,c in enumerate(PRICES):
            z=v[b-1,:len(curr)-c]+V[m]
            good=z<curr[c:]
            choices[b,c:][good]=m
            curr[c:][good]=z[good]
        if b in (1,2,4,8,32,128):
            # 15 vs 12 headers leaves 6 doubles for the tree per batch.
            budget=(63*b+6)//6
            a=budget
            counts=np.zeros(16,dtype=int)
            for j in range(b,0,-1):
                m=choices[j,a]
                counts[m]+=1
                a-=PRICES[m]
            assert counts.sum()==b and a>=0
            assert abs(v[b,budget]-V@counts)<1.e-10
            out[b]=counts
    return out

def run(fold):
    train,val,test,meta=load('sarcos',os.environ['DATA_ROOT'],fold)
    eig,V=np.linalg.eigh(train.T@train/len(train))
    U=(V[:,-3:]*np.sqrt(.9*eig[-3:])).reshape(7,4,3)
    H=1.-np.sum(U**2,axis=-1)
    assert H.min()>0 and np.linalg.svd(U,compute_uv=False).min()>1.e-9
    D=np.eye(4)/H[:,:,None]
    public=np.eye(3)+sum(U[i].T@np.diag(1/(1+H[i]))@U[i] for i in range(7))

    def sample(X,seed):
        rng=np.random.default_rng(seed)
        x=X.reshape(-1,7,4)
        h=x+rng.normal(size=x.shape)
        G=rng.normal(size=(*x.shape,4))
        J=.25*np.eye(4)+G@G.swapaxes(-1,-2)/4
        h1=np.einsum('nsij,nsj->nsi',J,x)+np.einsum('nsij,nsj->nsi',np.linalg.cholesky(J),rng.normal(size=x.shape))
        ans=[]
        for u in [0,1]:
            A=np.broadcast_to(D+np.eye(4),J.shape)+u*J
            C=np.linalg.inv(A)
            T=C@(D@U)
            z=h+u*h1
            b=np.einsum('nsij,nsi->nsj',T,z)
            loc=np.einsum('nsij,nsj->nsi',C,z)
            K=(D@U).swapaxes(1,2)@(U-T)
            ans.append((C,T,loc,b,K))
        W=ans[1][-1]-ans[0][-1]
        return x,h,J,h1,ans,W[:,:,IDX[0],IDX[1]]

    def get_block(Z,mask):
        x,h,J,h1,ans,W=Z
        ids=np.asarray([bool(mask>>i&1) for i in range(7)])
        _,T,loc,b,_=[np.where(ids.reshape((1,7)+(1,)*(a.ndim-2)),c,a) for a,c in zip(ans[0],ans[1])]
        return T,loc,b,W*ids[None,:,None]

    def risk(Z,mask):
        T,loc,b,w=get_block(Z,mask)
        mu=np.linalg.solve(public+unpack(w.sum(axis=1)),b.sum(axis=1)[...,None])
        pred=loc+(T@mu[:,None,:,:])[...,0]
        return float(np.mean((pred-Z[0])**2))
    v=sample(val,SEED+2*fold)
    z=sample(test,SEED+2*fold+1)
    masks=[j for j in range(128) if j.bit_count()<=4]
    vs={m:risk(v,m) for m in masks}
    ts={m:risk(z,m) for m in masks}
    rows=[]
    for choices in combinations(range(7),4):
        roles=list(choices)+sorted(set(range(7))-set(choices))
        M=[sum(1<<choices[j] for j in range(4) if u>>j&1) for u in range(16)]
        vloss=np.array([vs[i] for i in M])
        tloss=np.array([ts[i] for i in M])
        selected=policies(vloss)
        hindsight=policies(tloss)
        T,loc,b,w=get_block(z,M[-1])
        errors={}; mselist={}
        for method,bits,coded in [('coded',64,True),('tree',64,False),('tree32',32,False)]:
            sq=0.
            err=0.
            for start in range(0,len(test),32):
                sl=slice(start,start+32)
                Y,size=wire(b[sl],w[sl],roles,bits,coded)
                exact=public+unpack(w[sl].sum(axis=1))
                cov=np.linalg.inv(exact)
                mean=cov@b[sl].sum(axis=1)[...,None]
                for i,g in Y.items():
                    A=np.linalg.inv(public+unpack(g[:,3:]))
                    mu=A@g[:,:3,None]
                    pred=loc[sl,i]+(T[sl,i]@mu)[...,0]
                    err=max(err,float(abs(A-cov).max()),float(abs(mu-mean).max()))
                    sq+=float(np.sum((pred-z[0][sl,i])**2))
            errors[method]=err
            mselist[method]=sq/test.size
            if bits==64:
                assert err<1.e-9 and abs(mselist[method]-tloss[-1])<1.e-9
        blocks=[]
        for B,c in selected.items():
            bytes_=B*99*8+15*16
            treetotal=int((36*B+6*c@PRICES)*8+12*16)
            assert treetotal<=bytes_
            blocks.append(dict(B=B,wire=bytes_,tree_wire=treetotal,selected=c.tolist(),
                               tree_mse=float(c@tloss/B),test_oracle=float(hindsight[B]@tloss/B),
                               queries=float(sum(count*m.bit_count() for m,count in enumerate(c))/B)))
        rows.append(dict(roles=roles,validation=vloss.tolist(),test=tloss.tolist(),max_error=errors,
                         all_probes_mse=mselist,blocks=blocks))
    return dict(fold=fold,train=len(train),validation=len(val),test=len(test),seed=SEED,
             indices=PRICES.tolist(),layouts=rows)

if __name__=='__main__':
    for f in (0,1):
        print(f,flush=True)
        Path('batch'+str(f)+'.json').write_text(json.dumps(run(f),indent=2,allow_nan=False)+'\n')
