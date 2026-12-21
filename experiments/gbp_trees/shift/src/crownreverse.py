from crownnoise import *
def main():
 out=[]
 for s in ['pos','neg']:
  T=np.load(P/'sst-dev.npy');Y=transform(T[T[:,1]==1,3:],s);A=transform(np.load(P/'sst-train.npy')[:,3:],s)
  assert len(Y)==843 and len(A)==7921
  for name,g in [('tree',tree(A,False)),('coupled',tree(A,True)),('empirical',(np.bincount(code(A),minlength=128)+2/128)/(len(A)+2))]:
   for e in [.75,1.]:
    R=rows(g,Y,e)
    D=np.prod((1+e*F[None,:,:]*F[:,None,:])/2,axis=2)
    w=g.reshape(8,16).sum(0)@D
    W=(g[:,None]*V[:,:3]).reshape(8,16,3).sum(0)
    h=(D.T@W)/w[:,None]
    H=np.stack([F[:,c].prod(1) for k in range(4) for c in itertools.combinations(range(4),k)],1)
    f=H@np.linalg.solve(H.T@(w[:,None]*H),H.T@(w[:,None]*h))
    for j in [1,2]:
     for c in ['cubic','linear']:
      z=R[c][j]-R['full'][j];u=t.ppf(1-.025/4,len(z)-1)*z.std(ddof=1)/np.sqrt(len(z))
      out.append(dict(side=s,base=name,e=e,clip=j-1,control=c,full=R['full'][j].mean(),other=R[c][j].mean(),gain=z.mean(),low=z.mean()-u,high=z.mean()+u,valid=((f.min(0)>=0)&(f.max(0)<=1)).sum(),fmin=f.min(),fmax=f.max()))
 save('reverse',out)
if __name__=='__main__':main()
