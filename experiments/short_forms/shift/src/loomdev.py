from loomcore import *
def dev(z):
 tag,b,h=z;whole=tag=='mg';cls=None
 if tag in ('long','short'):
  base='private/facet/'+tag+'-new-'
  with np.load(base+'mask.npz')as f:key=f['key'].astype(float);mask=f['mask'][b]
  with np.load(base+'train.npz')as f:Y=f['A'][b,:64].astype(float)
  with np.load(base+'eval.npz')as f:Z=f['A'][b].astype(float)
  g=30;cls=np.arange(g)//6
 if tag=='hex':
  base='private/port/'+str(h)+'-'+str(b)
  with np.load(base+'-train.npz')as f:key=f['key'].astype(float);mask=f['mask'];Y=bits(f['raw'])
  with np.load(base+'-test.npz')as f:Z=bits(f['raw'])
  g=24;cls=np.arange(g)//4
 if tag=='tal':
  with np.load('private/glass/talis/train.npz')as f:key=f['key'].astype(float);mask=f['mask'][b];Y=(f['Y'][b]>=3).astype(float)
  with np.load('private/glass/talis/test.npz')as f:Z=(f['Y'][b]>=3).astype(float)
  g=4
 if whole:
  with np.load('private/glass/mg-train.npz')as f:Y=f['Y'][b].reshape(64,-1).astype(float);mask=f['mask'][b]
  with np.load('private/glass/mg-test.npz')as f:Z=f['Y'][b].reshape(128,-1).astype(float)
  g=32;key=np.tile(np.repeat([1.,-1],5),32)
 C,T=np.flatnonzero(mask),np.flatnonzero(~mask)
 k={'long':60,'short':30,'hex':24,'tal':4,'mg':8}[tag];out=[]
 for kind in ('star','blend','half','weak','learned','plain'):
  M=fit(Y,key.ravel(),g,kind,cls=cls)
  np.linalg.cholesky(M['L'])
  A=design(M,C,T,k,whole);fn=form(M,A,T,whole)
  pred=fn(Z);y=Z[:,ids(T) if whole else T]
  out.append(dict(rep=b,tag=tag,lang=h,method=kind,loss=np.mean((pred-y)**2),cap=M['cap']))
 return out
if __name__=='__main__':
 jobs=[(tag,b,0)for tag in ('long','short','mg','tal')for b in range(361 if tag=='tal' else 64)]
 with (R/'port-index.csv').open()as f:jobs += [('hex',int(r['rep']),int(r['lang']))for r in csv.DictReader(f)]
 collect('dev',jobs,dev)
