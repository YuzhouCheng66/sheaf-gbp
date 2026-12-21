from lyrecontrol import *
def fast(j,n,lib):
 out=[]
 for tag,pan in [('exact',panels(j,n)),('speed',transfer(j,n))]:
  src=list(csv.DictReader(open('results/shift/lyre-'+tag+str(j)+'.csv')))
  for desc,X,W,Y,V,_,_ in pan:
   start=time.perf_counter()
   B,mask=monotone()
   D,I,S,c=run(lib,sufficient(X,Y),B,[0,1])
   assert I.min()>=0
   rows=[]
   for h,col in enumerate([slice(0,6),slice(6,7)]):
    y,v=Y[:,col],V[:,col];base=np.mean((v*v).sum(1))
    for m,name in enumerate(('guard','mean','full')):
     ix=I[h,m];u,z=divmod(int(ix[0]),24**3);idx=u*51**3+np.ravel_multi_index(tuple(mask[list(np.unravel_index(z,(24,)*3))]),(51,)*3)
     l,L=lookup(idx,ix[1:],'all')
     tr,loss=estimate(send(X,l,L),send(W,l,L),y,v)
     assert np.max(abs(tr-S[h,m]))<1.e-9
     rows.append((h,name,idx,ix,base,tr,loss))
   elapsed=time.perf_counter()-start
   for h,name,idx,ix,base,tr,loss in rows:
    r=next(r for r in src if r['panel']==desc['panel'] and int(r['unit'])==desc['unit']and int(r['h'])==h and r['kind']=='all' and r['method']==name)
    p=np.array([float(r['p'+i])for i in '123']);d=np.array([float(r['d'+i])for i in '123'])
    assert np.all(D[h]<=d+1e-9)and np.all(base-loss<=p+1.e-9)
    if name=='guard':assert min(tr/d)<=float(r['train'])+1e-9
    elif name=='mean':assert sum(tr)<=sum(float(r['a'+i])for i in '123')+1e-9
    else:assert abs(tr[2]-D[h,2])<1e-9
    out.append(dict(panel=desc['panel'],unit=desc['unit'],h=h,method=name,branch=idx,word=''.join(map(str,ix[1:])),l1=loss[0],l2=loss[1],l3=loss[2],a1=tr[0],a2=tr[1],a3=tr[2],d1=D[h,0],d2=D[h,1],d3=D[h,2],train=min(tr/d),native=min(tr/D[h]),audit=min((base-loss)/p),sec=c,total=elapsed))
 put('fast'+str(j),out)
if __name__=='__main__':fast(int(sys.argv[1]),int(sys.argv[2]),bind(sys.argv[3]))
