from kelpalign import *
ann=read(info('human')[0])
print(Counter(str(x['score'])[:16] for r in ann for x in r['annotations']).most_common(10))
pp=read(info('verdict')[0]);ix=Counter(x['response'] for x in pp)
out=[]
for t in info('human'):
 r=read(t)
 out.append(dict(name=t['name'],n=len(r),by_response=sum(ix[x['gen_answer']]==1 for x in r)))
print(out)
for k in [0,1,9,14]:
 r=read(info('verdict')[k]);print(Counter(x['nv_accuracy']for x in r).most_common(6))
put('meta0',out)
