"""Test baselines for J.10 using exactly the same source loader and origin filters."""
from lyreoutside import panel,put
import numpy as np
out=[]
for d in range(3):
 x,Y,w,V=panel(d)
 for h,col in enumerate([slice(0,6),slice(6,7)]):
  y,v=Y[:,col],V[:,col]
  q=y.mean(0)
  assert abs(q).max()<1e-8 and abs(np.mean((y*y).sum(1))-1)<1e-8
  out.append(dict(panel=d,h=h,fit=len(y),test=len(v),prior=np.mean(((v-q)**2).sum(1)),bias2=np.square(v.mean(0)-q).sum(),variance=np.var(v,axis=0).sum()))
put('prior0',out)
