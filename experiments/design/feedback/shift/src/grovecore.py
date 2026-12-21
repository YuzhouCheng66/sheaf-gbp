"""Five outlets with identical statistical splits across methods."""
from pathlib import Path
import csv,itertools,time,sys,zipfile,io
import numpy as np
ROOT=Path('results/shift')
def save(label,rows):
    with (ROOT/('grove-'+label+'.csv')).open('x',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
    print(label,len(rows),flush=True)
def eig(M):
    l,U=np.linalg.eigh((M+M.T)*.5)
    return l[::-1],U[:,::-1]
def top(M,k):return eig(M)[0][:k].sum()
def psd(M):
    l,V=eig(M)
    return (V*l.clip(min=0))@V.T
def raw(i):
    if i<6:
        rng=np.random.default_rng(17413+i);train=[];dev=[];test=[]
        for c in range(10):
            a=200*c+rng.permutation(200)
            if i==0:train.extend(a[:120]);dev.extend(a[120:160]);test.extend(a[160:])
            elif c//2==i-1:test.extend(a)
            else:train.extend(a[:150]);dev.extend(a[150:])
        ids=train+dev+test
        assert sorted(ids)==list(range(2000))
        with zipfile.ZipFile('private/ic/mfeat.zip') as z:
            data={g:np.loadtxt(io.BytesIO(z.read('mfeat-'+g)))[ids]for g in ('fac','fou','kar','mor','pix','zer')}
        unit=np.arange(400);n=1200;s=1600
    elif i==6:
        with zipfile.ZipFile('private/ia/signals.zip')as z:
            def load(key):
                filename=next(a for a in z.namelist() if a.endswith('/'+key)and '__MACOSX'not in a)
                return np.loadtxt(io.BytesIO(z.read(filename)))
            tr,te=(load(a+'/subject_'+a+'.txt')for a in ('train','test'))
            assert not set(tr)&set(te) and len(set(te))==9
            pick=np.isin(tr,np.unique(tr)[-4:])
            ix=np.r_[np.flatnonzero(~pick),np.flatnonzero(pick),len(tr)+np.arange(len(te))]
            n=int(sum(~pick));s=len(tr);unit=np.unique(te,return_inverse=True)[1].ravel()
            data={}
            for name in ['body_'+a+'_'+b for a in ['acc','gyro']for b in 'xyz']:
                data[name]=np.vstack([load(a+'/Inertial Signals/'+name+'_'+a+'.txt')for a in ('train','test')])[ix]
        assert len(ix)==10299
    else:
        key=['04','08'][i-7];A=np.load('private/jo/PEMS'+key+'.npz')['data'][:,:,0].astype(float)
        assert np.isfinite(A).all() and len(A)%288==0
        ix=np.arange(1,len(A));n=32*288-1;s=39*288-1;unit=ix[s:]//288-39
        yield 'pems'+key,A[:-1],np.array_split(A[1:],5,axis=1),n,s,unit
        return
    for g,v in data.items():
        yield g,v,[y for name,y in data.items()if name!=g],n,s,unit
class Study:
    def __init__(self,item,limit=32):
        self.name,src,tgt,n,s,self.unit=item;self.n=n;self.s=s
        def std(x):
            m=x[:n].mean(0);sd=x[:n].std(0);sd[sd<1.e-12]=1
            return (x-m)/sd
        z=std(src);l,U=eig(z[:n].T@z[:n]/n)
        d=min(int((l>1.e-8*l[0]).sum()),limit)
        self.white=U[:,:d]/np.sqrt(l[:d]);self.d=d
        self.Z=z;self.X=z@self.white
        self.Y=[std(t)/np.sqrt(5*t.shape[1])for t in tgt]
        self.T=[self.X[:n].T@y[:n]/n for y in self.Y]
        self.H=[t@t.T for t in self.T];self.C=sum(self.H)
        self.l,self.pool=eig(self.C);self.cache=[eig(h)for h in self.H]
        assert d>=5 and np.max(abs(self.X[:n].T@self.X[:n]/n-np.eye(d)))<1.e-7
        self.base=sum(np.sum(y*y,axis=1)for y in self.Y)
        self.counts=np.bincount(self.unit);self.nt=len(self.unit)
        self.sq=self.base[:n].mean()
    def units(self,a):
        assert len(a)==self.nt and np.isfinite(a).all()
        return np.bincount(self.unit,weights=a)/self.counts
    def evaluate(self,plan):
        w,rs,cs=plan;signal=self.X[self.n:]@w
        loss=sum(((signal@e@c-y[self.n:])**2).sum(axis=1)for y,e,c in zip(self.Y,rs,cs))
        gain=sum(2*np.sum(t*(w@e@c))-np.sum((w@e@c)**2)for t,e,c in zip(self.T,rs,cs))
        return gain,loss[:self.s-self.n].mean(),self.units(loss[self.s-self.n:])
    def fixed(self,k):
        w=self.pool[:,:k]
        return w,[np.eye(w.shape[1]) for _ in self.T],[w.T@t for t in self.T]
    def sep(self,b=2):
        q=[V[:,:b]for l,V in self.cache];w=np.column_stack(q)
        return w,[np.eye(5*b)[:,j*b:j*b+b]for j in range(5)],[u.T@t for u,t in zip(q,self.T)]
    def matrices(self,bs):
        lower=[];upper=[]
        for b,(e,V) in zip(bs,self.cache):
            u=V[:,:b];r=e[b]if b<len(e)else 0
            lower.append((u*(e[:b]-r))@u.T);upper.append((u*e[:b])@u.T)
        return sum(lower),sum(upper)
    def plan(self,w,bs=3):
        if np.isscalar(bs):bs=[int(bs)]*5
        rs=[];cs=[]
        for H,t,b in zip(self.H,self.T,bs):
            v=eig(w.T@H@w)[1][:,:b]
            rs.append(v);cs.append((w@v).T@t)
        return w,rs,cs
    def alternate(self,w,bs=3,maxit=72):
        prev=-np.inf;k=w.shape[1]
        for it in range(maxit+1):
            plan=self.plan(w,bs)
            gain=sum(np.sum(c**2)for c in plan[2])
            assert gain>=prev-1.e-8
            if gain-prev<2.e-11 or it==maxit:return gain,plan,it
            G=np.zeros_like(self.C)
            for C,T in zip(plan[2],self.T):
                L,D=eig(C@C.T)
                v=L>1.e-12
                B=T@C.T@D[:,v]/np.sqrt(L[v])
                G+=B@B.T
            prev=gain;w=eig(G)[1][:,:k]
    def starts(self,k=5,b=3):
        L,J=self.matrices([b]*5)
        return [self.pool[:,:k],eig(J)[1][:,:k],eig(L)[1][:,:k]]
    def opt(self,k=5,b=3):
        return max([self.alternate(w,b)for w in self.starts(k,b)],key=lambda x:x[0])
    def nested(self):
        # Shared nested messages with length optimized at total cost <=20, pooled order.
        t=np.array([np.sum((self.pool.T@v)**2,axis=1)for v in self.T])
        best=(-1,None)
        for k in range(1,min(15,self.d)+1):
            prev={0:(0.,())}
            for gains in t:
                cur={}
                for r,(score,pattern)in prev.items():
                    for b in range(1,min(k,20-k-r)+1):
                        z=score+gains[:b].sum()
                        if r+b not in cur or z>cur[r+b][0]:cur[r+b]=(z,pattern+(b,))
                prev=cur
            if prev:
                value,bs=max(prev.values())
                if value>best[0]:best=(value,bs)
        bs=best[1];w=self.pool[:,:max(bs)]
        return w,[np.eye(max(bs))[:,:b]for b in bs],[w[:,:b].T@t for b,t in zip(bs,self.T)]
    def fourth(self):
        scores=[]
        for h in self.H:
            w=self.pool[:,:3];Z=np.eye(self.d)-w@w.T
            l,V=eig(Z@h@Z)
            scores.append((l[0],V[:,0]))
        j=int(np.argmax([v[0]for v in scores]))
        w=np.column_stack((self.pool[:,:3],scores[j][1]))
        bs=[3+int(q==j)for q in range(5)]
        return w,[np.eye(4)[:,:b]for b in bs],[w[:,:b].T@t for b,t in zip(bs,self.T)]
def subjects(i):
    return [Study(item)for item in raw(i)]
