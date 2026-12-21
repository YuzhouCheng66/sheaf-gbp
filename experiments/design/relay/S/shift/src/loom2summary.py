from loom2digest import *
def analyze(label,data):
 out=[];effects=[]
 def ci(o,field,x,primary=False):
  v=np.asarray(x);mu=v.mean();se=v.std(ddof=1)/np.sqrt(len(v));q=.05/(4 if primary else 1)
  half=t.ppf(1-q/2,len(v)-1)*se
  effects.append({**o,'field':field,'N':len(v),'delta':mu,'lo':mu-half,'hi':mu+half,'pct':100*(1-q),'win':int((v>1.e-12).sum()),'tie':int((abs(v)<=1.e-12).sum())})
 for kind in sorted(set(r['kind']for r in data)):
  sub=[r for r in data if r['kind']==kind]
  for n in sorted(set(int(r['n'])if label=='fresh'else 0 for r in sub)):
   rows=sorted([r for r in sub if not n or int(r['n'])==n],key=lambda r:r['unit'])
   s={b:[r for r in rows if int(r['bonus'])==b]for b in range(3)}
   o=dict(sample=label,kind=kind,train=n,blocks=len(s[0]))
   if n:assert len(s[0])==48
   def x(key,b=0):return np.array([float(r[key])for r in s[b]])
   av={**o}
   for k,v in s[0][0].items():
    if k in ['kind','fold','unit','bonus','n'] or not v or k.startswith(('count','cut')):continue
    av[k]=np.median(x(k)) if k=='ms' else np.average(x(k),weights=x('nt') if kind=='tau' else None)
   av.update(explained_ratio=(av['base']-av['early'])/(av['base']-av['late']),train_ratio=av['tr_early']/av['tr_late'])
   if kind=='tau':
    z=defaultdict(list)
    for r in group('tauext',8):z[r['unit'],r['item']].append(float(r['diff']))
    assert len(z)==70 and all(len(v)==70 for v in z.values())
    ci(o,'late',[np.mean(v)for v in z.values()]);assert abs(effects[-1]['delta']-av['late']+av['early'])<1.e-9
   else:
    for f in 'late oracle high low equal neyman refitpost'.split():
     if f in av:ci(o,f,x(f)-x('early'),n==512 and f in ('late','oracle'))
    for f in ['err10','err25','blind10','blind25']:
     ci(o,f,x('late')-x(f))
    if n==512:
     for f in ['uniform2','uniform3','uniform9']:ci(o,f,x('uniform1')-x(f))
     for b in [1,2]:
      av['plus'+str(b)]=x('late',b).mean();ci(o,'plus'+str(b),x('late',b)-x('early'))
   out.append(av)
 return out,effects
if __name__=='__main__':
 a,b=analyze('fresh',list(group('price',8)));c,d=analyze('old',list(group('extend',8)))
 save('overview',a+c);save('effect',b+d)
