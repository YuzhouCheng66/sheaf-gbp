"""Post hoc noise sweeps. Independent BSC sums. No simulation or text."""
from crownfit import *
from scipy.stats import t
F=Z*2-1
def rows(g,Y,e):
 D=np.prod((1+e*F[None,:,:]*F[:,None,:])/2,axis=2)
 assert np.allclose(D.sum(1),1.)
 w=g.reshape(8,16).sum(0)@D
 W=(g[:,None]*V[:,:3]).reshape(8,16,3).sum(0)
 h=(D.T@W)/w[:,None]
 M=np.eye(9)[labels['pair']]
 H=np.stack([F[:,c].prod(1) for k in range(5) for c in itertools.combinations(range(4),k)],1)
 out={}
 for tag,mat in [('linear',H[:,:5]),('pairs',H[:,:11]),('cubic',H[:,:15]),('full',H),('group',M),('groupA',np.c_[H[:,0],F@shapes['pair']])]:
  p=mat@np.linalg.solve((mat.T*w)@mat,(mat.T*w)@h)
  if tag=='full':assert abs(p-h).max()<1.e-10
  test=lambda p: (D[code(Y[:,3:])]*np.square(p[None,:,:]-Y[:,None,:3]).mean(2)).sum(1)
  out[tag]=(float(w@np.square(p-h).mean(1)),test(p),test(p.clip(0,1)))
 return out
def main():
 out=[];pa=[];adj=[]
 for s in ['pos','neg']:
  T=np.load(P/'sst-test.npy');Y=transform(T[T[:,1]==1,3:],s);A=transform(np.load(P/'sst-train.npy')[:,3:],s)
  for tag,g in [('tree',tree(A,False)),('coupled',tree(A,True)),('empirical',(np.bincount(code(A),minlength=128)+2/128)/(len(A)+2))]:
   for e in [.1,.25,.5,.75,1.]:
    R=rows(g,Y,e)
    for k,(l,u,c) in R.items():
     out.append(dict(side=s,base=tag,e=e,method=k,bayesgap=l,test=u.mean(),clip=c.mean(),se=u.std(ddof=1)/len(u)**.5))
    for a,b in [('full','linear'),('cubic','linear'),('full','cubic'),('group','full'),('groupA','linear')]:
     d=R[b][1]-R[a][1]
     pa.append(dict(side=s,base=tag,e=e,method=a,control=b,model=R[b][0]-R[a][0],gain=d.mean(),se=d.std(ddof=1)/len(d)**.5))
  S={(int(row['n']),row['method']):np.fromstring(row['scores'],sep=' ')for row in tab('cases')if row['side']==s}
  for n in sorted(set(i for i,k in S)):
   for j,(a,b)in enumerate([('pair','raw'),('pair','cross'),('pair','total'),('tree','treeG'),('cellraw','raw'),('cellpair','cellraw'),('sibling','tree'),('cellpair','pair'),('pair','ridgepair'),('pair','logpair'),('pair','treeG'),('cellpair','tree')]):
    d=S[n,b]-S[n,a];r=t.ppf(1-.025/6,len(d)-1)*d.std(ddof=1)/len(d)**.5
    adj.append(dict(side=s,n=n,method=a,control=b,group='original' if j<6 else 'posthoc',gain=d.mean(),lo=d.mean()-r,hi=d.mean()+r))
 save('noise',out);save('noisepairs',pa);save('adj',adj)
if __name__=='__main__':main()
