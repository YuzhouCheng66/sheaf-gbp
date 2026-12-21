"""Target transfer across real views. Quadratic risks include additive readout noise exactly."""
from loom2minimax import *
import zipfile,io
def prep(f):
 p=Path('private/ic/mfeat.zip')
 assert hashlib.sha256(p.read_bytes()).hexdigest()=='898a50a7637f1ed5a8cee2493aaa0e7f4d52795c412f59b0969ec7c3046ee7bd'
 rng=np.random.default_rng(17413+f);tr=[];te=[]
 for c in range(10):
  s=200*c+rng.permutation(200)
  if not f:tr.extend(s[:120]);te.extend(s[160:])
  elif c//2==f-1:te.extend(s)
  else:tr.extend(s[:150])
 assert len(tr)==1200 and len(te)==400
 data={}
 with zipfile.ZipFile(p)as z:
  for name in ('fac','fou','kar','mor','pix','zer'):
   M=np.loadtxt(io.BytesIO(z.read('mfeat-'+name)))
   sd=M[tr].std(0);sd[sd==0]=1.
   data[name]=(M[tr+te]-M[tr].mean(0))/sd
 return data
def eig(M):
 l,U=np.linalg.eigh(M)
 return np.maximum(l[::-1],0.),U[:,::-1]
def evaluate(f):
 data=prep(f);n=1200;B=16;v=4.;rows=[]
 for src,Z in data.items():
  d=min(16,Z.shape[1]);a,U=eig(Z[:n].T@Z[:n]/n)
  assert a[d-1]>1.e-7
  X=Z@U[:,:d]/np.sqrt(a[:d])
  assert np.max(abs(X[:n].T@X[:n]/n-np.eye(d)))<1.e-8
  Y={j:y/np.sqrt(y.shape[1])for j,y in data.items() if j!=src}
  T={j:X[:n].T@y[:n]/n for j,y in Y.items()}
  G={j:z@z.T for j,z in T.items()}
  C=X[n:].T@X[n:]/len(X[n:])
  H={j:X[n:].T@y[n:]/len(X[n:])@T[j].T for j,y in Y.items()}
  pooled=sum(G.values())/5;_,U=eig(pooled)
  h0,_,_,cert=minimax(np.ones(d),v,B);u=np.full(d,B/d)
  def run(label,orient,h,k,group,copy=False):
   A=unit(h,B)@orient.T
   P=np.linalg.solve(A@A.T+v*np.eye(B),A)
   W=orient*np.sqrt(h/(v+h))
   assert np.max(abs(A.T@P-W@W.T))<1.e-7
   L=pooled if copy else None
   for j in group:
    g=G[j];M=L if copy else g
    _,Q=eig(W.T@M@W)
    E=W@Q[:,:k]
    gain=np.trace(E.T@g@E)
    F=E@E.T
    est=2*np.trace(F@H[j])-np.trace(F@C@F@g)-np.trace((F-F@F)@g)
    assert np.isfinite(est)
    if k==1 and f==0:
     r=Y[j][n:]-X[n:]@F@T[j]
     noise=np.trace((F-F@F)@g)
     assert abs(np.mean((Y[j][n:]**2-r*r).sum(1))-noise-est)<1.e-8
    base=np.mean((Y[j][n:]**2).sum(1))
    rows.append(dict(fold=f,src=src,tgt=j,d=d,k=k,rule=label,guarantee=cert['alpha'],train=gain,test=est,base=base,risk=base-est))
  for k in range(1,d+1):
   for j in G:
    w,V=eig(G[j]);w[k:]=0.
    h=energy(np.ones(d),v,B,w)
    run('known',V,h,k,[j]);r0=rows[-1]['train']
    assert abs(r0-w@(h/(v+h)))<1.e-7
    run('aligned',V,h0,k,[j])
    assert rows[-1]['train']+1.e-7>=r0*cert['alpha']
    run('reversed',V[:,::-1],h0,k,[j])
   for nm,h in [('pooled',h0),('uniform',u)]:
    run(nm,U,h,k,G)
    run(nm+'_copy',U,h,k,G,True)
 return rows
if __name__=='__main__':save('flag'+sys.argv[1],evaluate(int(sys.argv[1])))
