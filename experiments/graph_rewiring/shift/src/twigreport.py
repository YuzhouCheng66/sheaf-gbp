"""Summarise matched models. Resample time days only after averaging paired masks."""
from twigdata import *
from collections import defaultdict
grid=defaultdict(dict)
def read(f):
 with f.open(newline='') as h:yield from csv.DictReader(h)
for part in ('fit','panel','syn','road','alt','width','stop'):
 files=[R/'twig-stop.csv'] if part=='stop' else sorted(R.glob('twig-'+part+'[0-9].csv'))
 assert files
 for f in files:
  for row in read(f):
   s=int(row['seed']);key=row['method']+'_'+row['graph']
   case=row['task']+('N' if s>100000 else 'F' if s>=91700 else '')
   data=grid[case,key]
   assert s not in data and np.isfinite(float(row['mse']))
   row['traffic']=int(row['msg'])*(4 if key.startswith('sage_') else 8)
   if case.startswith('p0'):
    assert abs(np.mean([float(row['b'+str(j)])for j in range(14)])-float(row['mse']))<1e-7
   data[s]=row
for x in read(R/'twig-speed.csv'):
 r=grid[x['task'],x['name']][int(x['seed'])]
 assert x['mse']==r['mse']
 r['native_us']=x['native_us']
def stats(aa,field,fn=np.mean,mul=1.):
 a=[float(x[field])*mul for x in aa if x.get(field,'')!='']
 return float(fn(a)) if a else ''
out=[]
for (t,k),data in sorted(grid.items()):
 panel=t[-1] in 'NF'
 assert len(data)==(3 if k.startswith('sage_') else 12 if panel else 8),(t,k,len(data))
 ids=sorted(data)
 for group,ss in [('all',ids),('matched3',ids[:3])]:
  aa=[data[i]for i in ss]
  z=dict(task=t,model=k,group=group,n=len(aa),ids=' '.join(map(str,ss)))
  for x in ('mse','acc','rmse','pop','shifted','valid','rank','cutrank','modes','pr','jac','mind','meand','reach','edges','rounds','steps','serial','budget_mse','budget_msg','msg','hops','traffic','bytes','first','cum4','xrank'):
   z[x]=stats(aa,x)
  z['sd_mse']=stats(aa,'mse',lambda q:np.std(q,ddof=1))
  for x in ('graph','fit'):z[x+'_ms']=stats(aa,x+'_s',np.median,1e3)
  for x in ('us','cache_us','native_us'):z[x]=stats(aa,x,np.median)
  z['native_n']=sum(x.get('native_us','')!=''for x in aa)
  out.append(z)
save('summary',out)
pairs=[]
rng=np.random.default_rng(6528710)
days=((rng.integers(14,size=(10000,5,1))+np.arange(3))%14).reshape(10000,15)[:,:14]
resamples={n:rng.integers(n,size=(10000,n))for n in(3,8)}
for t in sorted(set(t for t,k in grid)):
 road=t.startswith('p0')
 m=16 if road else 2**int(t[-1])
 left=['gbp_task1','stack4_task','chord_'+str(m),'chord_'+str(m//4),'gbp_taskG','early_taskG','early_task1','route_2','walk_task1','sage_task1','sage_taskG']
 right=['gbp_orig','gbp_usage','gbp_base','gbp_rand','gbp_fosr','gbp_gtr','gbp_shuffle','gbp_taskG','gbp_task1','stack4_base','avg4_task','stack4_task','chord_'+str(m),'chord_'+str(m//4),'walk_orig','walk_gtr','walk_fosr','walk_task1','walk_taskG','sage_orig','sage_gtr','sage_fosr','sage_task1','sage_taskG','route_2','route_'+str(m),'ridge1_direct','ridge4_direct','dense_direct','one_taskG','early_taskG','early_task1','early_orig','early_fosr','early_gtr','prior_none']
 for a in left:
  for b in right:
   if a==b or not (t,a) in grid or not(t,b) in grid:continue
   A=grid[t,a];B=grid[t,b];ii=sorted(A.keys()&B.keys())
   def values(d,field):return np.array([float(d[i][field]) for i in ii])
   x=values(A,'mse');y=values(B,'mse')
   gain=y-x
   if road:
    diff=np.array([(values(B,'b'+str(j))-values(A,'b'+str(j))).mean() for j in range(14)])
    samp=diff[days].mean(1)
    unit='paired_days_circular_L3'
   else:
    diff=gain
    samp=diff[resamples[len(diff)]].mean(1)
    unit='paired_seeds'
   assert abs(gain.mean()-diff.mean())<1e-7
   lo,hi=np.quantile(samp,[.025,.975])
   pairs.append(dict(task=t,A=a,B=b,n=len(ii),ids=' '.join(map(str,ii)),mse_A=x.mean(),mse_B=y.mean(),gain_B_minus_A=gain.mean(),unit=unit,low=lo,high=hi,positive_units=(diff>1e-10).sum(),units=len(diff),positive_pairs=(gain>1e-10).sum()))
save('paired',pairs)
print('Rows:',sum(map(len,grid.values())))
