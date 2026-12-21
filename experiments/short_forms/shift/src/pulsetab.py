"""Both reference foundation classifiers on the fixed training-only plan."""
import os,sys,csv,traceback,time
from pathlib import Path
import numpy as np,torch
from mpi4py import MPI
from collections import defaultdict
R=Path('results/shift');P=Path('private/pulse')
c=MPI.COMM_WORLD;torch.set_num_threads(1);torch.set_num_interop_threads(1)
kind=os.environ['PULSE_CLASSIFIER']
if kind=='tab':
 from tabpfn import TabPFNClassifier
 file=Path('private/form/tab/tabpfn-v2-classifier-v2_default.ckpt')
 def classifier(seed):return TabPFNClassifier(device='cpu',model_path=str(file),n_estimators=4,random_state=seed,n_jobs=1)
else:
 assert kind=='ref'
 from tabicl import TabICLClassifier
 file=P/'tabicl-classifier-v2-20260212.ckpt'
 def classifier(seed):return TabICLClassifier(device='cpu',model_path=str(file),n_estimators=4,random_state=seed,n_jobs=1,allow_auto_download=False)
def run():
 with (R/'pulse-frozen.csv').open()as f:rows=[v for v in csv.DictReader(f)if v['n']=='64']
 vals=[];num=0
 for tag,d in [('st',8),('en',4)]:
  with np.load(P/(tag+'-train.npz'))as f:train=f['data'];masks=f['mask']
  with np.load(P/(tag+'-test.npz'))as f:test=f['data'];assert np.array_equal(masks,f['mask'])
  for z in rows:
   if z['tag']!=tag:continue
   b=int(z['rep']);A=np.fromstring(z['queries'],int,sep=' ')
   assert masks[b,A].all()
   S=(A[:,None]*d+np.arange(d)).ravel();T=np.flatnonzero(~np.repeat(masks[b],d))
   X=train[b,:64][:,S].astype('f');Z=test[b][:,S].astype('f')
   for j in T:
    num+=1
    if (num-1)%c.size!=c.rank:continue
    y=train[b,:64,j].astype(int)
    t=time.perf_counter();flat=int(not np.ptp(y))
    if not flat:
     model=classifier(255173+10000*(tag=='en')+b*120+int(j))
     model.fit(X,y);a=time.perf_counter()-t
     p=model.predict_proba(Z)[:,1];del model
    else:a=0.;p=np.full(len(Z),(y.sum()+1)/66.)
    v=time.perf_counter()-t-a
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    vals.append((tag,b,j,np.mean((test[b,:,j]-p)**2),a,v,flat))
    if c.rank==0 and len(vals)%5==1:print('progress',len(vals),flush=True)
 U=c.gather(vals,root=0)
 if c.rank==0:
  L=defaultdict(list)
  for t in U:
   for tag,b,j,*r in t:L[tag,b].append((j,*r))
  assert len(L)==len(rows)==141 and sum(map(len,L.values()))==num==5176
  with (R/('pulse-'+kind+'.csv')).open('x')as f:
   w=csv.writer(f);w.writerow('tag rep n queries targets brier fit_s batch_s flat'.split())
   for z in rows:
    tag=z['tag'];b=int(z['rep']);J,e,a,v,k=np.array(sorted(L[tag,b])).T
    assert len(set(J))==len(J)==(56 if tag=='st'else 16)
    w.writerow([tag,b,64,z['queries'],len(J),e.mean(),a.sum(),v.sum(),int(k.sum())])
  print('evaluated',num,flush=True)
if __name__=='__main__':
 try:run()
 except BaseException:traceback.print_exc();sys.stdout.flush();sys.stderr.flush();c.Abort(1)
