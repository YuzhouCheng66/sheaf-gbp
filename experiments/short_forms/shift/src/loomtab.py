"""Secondary independent holdout comparator. TabPFN v2 with the same binary evidence and targets."""
import csv,os,sys,traceback,itertools,warnings
from pathlib import Path
from collections import defaultdict
from mpi4py import MPI
import numpy as np
from time import perf_counter as now
import torch
from tabpfn import TabPFNClassifier
torch.set_num_threads(1);torch.set_num_interop_threads(1)
P=Path('private/port');R=Path('results/shift')
ck=Path('private/form')/'tab'/'tabpfn-v2-classifier-v2_default.ckpt'
c=MPI.COMM_WORLD
from loomcore import panel,bits
def main():
 with (R/'loom-plan.csv').open()as f:D={int(a['rep']):a for a in csv.DictReader(f) if a['method']=='split'}
 assert len(D)==64
 pairs=[];tasks=0
 H,_,m,_=panel();Z0,_,m1,_=panel('eval');H,Z0=bits(H),bits(Z0)
 assert np.array_equal(m,m1)
 for b,r in sorted(D.items()):
  A=np.fromstring(r['queries'],dtype=int,sep=' ');T=np.flatnonzero(~m[b])
  assert len(A)==len(set(A))==40 and m[b,A].all()
  X=H[b][:64,A].astype('f');Z=Z0[b][:,A].astype('f')
  train=H[b][:64].reshape(64,-1);test=Z0[b].reshape(128,-1)
  for i in T:
   tasks+=1
   if (tasks-1)%c.size!=c.rank:continue
   y=train[:,i].astype(int)
   t=now()
   single=len(np.unique(y))==1
   if single:
    train_s=0.;p=np.full(len(test),(y.sum()+1)/(len(y)+2))
   else:
    model=TabPFNClassifier(device='cpu',model_path=str(ck),n_estimators=4,random_state=113654+320*b+int(i),n_jobs=1)
    model.fit(X,y);train_s=now()-t
    p=model.predict_proba(Z)[:,1];del model
   pred_s=now()-t-train_s
   assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
   err=.5*(1-np.sign(p-.5)*(2*test[:,i]-1))
   pairs.append((b,int(i),np.mean((test[:,i]-p)**2),np.mean(err),train_s,pred_s,int(single)))
   if c.rank==0 and len(pairs)%5==1:print('progress',len(pairs),flush=True)
 assert tasks==5120
 data=c.gather(pairs,root=0)
 if c.rank==0:
  rows=defaultdict(list)
  for b,i,*z in itertools.chain(*data):rows[b].append((i,*z))
  assert set(rows)==set(D)
  with (R/'loom-tab.csv').open('x') as f:
   w=csv.writer(f);w.writerow('rep k queries targets brier error train_s batch_s constant'.split())
   for key,values in sorted(rows.items()):
    j,loss,err,fit,pred,single=np.array(sorted(values)).T
    assert len(set(j))==len(j)==80
    w.writerow([key,40,D[key]['queries'],len(j),loss.mean(),err.mean(),fit.sum(),pred.sum(),int(single.sum())])
  print('completed',tasks)
if __name__=='__main__':
 try:main()
 except BaseException:traceback.print_exc();sys.stdout.flush();sys.stderr.flush();c.Abort(1)
