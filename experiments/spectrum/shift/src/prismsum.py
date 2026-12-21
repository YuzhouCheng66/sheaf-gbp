from roomcheck import *
def table(k):return read('prism-'+k)
def put(k,v):save('prism-'+k,v)
def key(z):return (int(z['rep']),int(z['task']))
def groups(rows,field,names,metrics):
 out=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
 seen=set()
 for z in rows:
  t=z['tag'];b=key(z);j=int(z['fold']);m=z[field]
  assert (t,b,j,m)not in seen and m in names
  seen.add((t,b,j,m))
  if field=='method'and 'allocation'in z:
   assert sum(map(int,z['allocation'].split()))==int(z['calls'])
  if field=='contrast':check(float(z['other'])-float(z['focus']),z['delta'])
  for k in metrics:
   if z[k]!='':
    v=float(z[k]);assert math.isfinite(v)
    out[t,m,k][b][j].append(v)
 assert len(seen)==(57+70*70)*len(names)
 for (t,m,k),h in out.items():
  assert len(h)==(70 if t=='tau'else 57)
  for b,a in h.items():
   assert len(a)==(70 if t=='tau'else 1)
 return {k:{b:sum(v[0] for v in a.values())/len(a)for b,a in h.items()}for k,h in out.items()}
def meanf(h):return st.mean(h.values())
def pairs(V,t,focus,controls,label,k='loss'):
 rows=[]
 for r in controls:
  x,y=V[t,focus,k],V[t,r,k]
  rows.append(dict(tag=t,family=label,metric=k,method=focus,control=r,left=meanf(x),right=meanf(y),adjust=len(controls),**pair([y[j]-x[j]for j in x],len(controls))))
 return rows
def main():
 design='A_shared A_ind B_even B_reverse D_half'.split()
 gains=table('gains')
 cols='focus other delta pre blind blind48 mc leftcost rightcost'.split()
 V=groups(gains,'contrast',design,cols)
 bg=[];sens=[];tests=[]
 for t in ['llm','tau']:
  r=8 if t=='llm'else 4
  for k in design:
   M=lambda m:V.get((t,k,m),{})
   d=M('delta');a=2 if k[0]!='D'else 1
   x=dict(tag=t,contrast=k,units=len(d),adjust=a,**{j:meanf(M(j))if M(j)else '' for j in cols if j!='delta'},**pair(list(d.values()),a))
   for nm in ['pre','blind','blind48','mc']:
    q=M(nm)
    x[nm+'_mae']=st.mean(abs(q[i]-v)for i,v in d.items())
    x[nm+'_correct']=sum((q[i]>0)==(v>0)for i,v in d.items())
    x[nm+'_regret']=st.mean(abs(v)if (q[i]>0)!=(v>0)else 0. for i,v in d.items())
   bg.append(x)
   if t=='tau':
    for u in ['0','1','2','same','diff']:
     f=[z for z in gains if z['tag']==t and z['contrast']==k and (z['rep']==u if u.isdigit()else int(z['together'])==int(u=='same'))]
     sens.append(dict(group=u,contrast=k,n=len(set(map(key,f))),delta=mean(f,'delta'),left=mean(f,'focus'),right=mean(f,'other')))
 put('design',bg);put('sensitivity',sens)
 del V,gains
 methods='focus bounded gauss oas total ridge pmf pmffree irt irtfree focusfree gaussfree oasfree concentrate bal train reverse balfixed trainfixed reversefixed regular shared halffixed prior'.split()
 cols='loss calls bits mae cost params single batch setup'.split()
 U=groups(table('scores'),'method',methods,cols);res=[]
 for t in ['llm','tau']:
  for m in methods:
   row=dict(tag=t,method=m)
   for k in cols:
    L=U.get((t,m,k),{});row[k]=(st.median(L.values())if k in ['params','single','batch','setup']else meanf(L)) if L else ''
   res.append(row)
  for a,b,c in [('focus','gauss oas total ridge pmf irt','matched'),('focus','pmffree irtfree gaussfree oasfree focusfree concentrate prior','free'),('focusfree','pmffree irtfree gaussfree oasfree concentrate','adaptive'),('focus','bounded shared regular halffixed','diagnostics'),('train','bal reverse trainfixed','retrain'),('trainfixed','balfixed reversefixed','fixed')]:
   tests.extend(pairs(U,t,a,b.split(),c))
 put('operational',res);put('pairs',tests)
 for z in bg:
  print(z['tag'],z['contrast'],*[round(z[x]*1000,4) for x in 'focus other delta lo hi pre blind blind48 mc pre_mae blind_mae'.split()],z['win'])
 for z in res:
  print(z['tag'],z['method'],*[round(z[x],6 if x=='loss'else 3)if z[x]!=''else '-' for x in 'loss calls single cost'.split()])
if __name__=='__main__':main()
