"""No corpus updates, record IDs, labels, oracle type or original positions enter the features."""
import numpy as np
from collections import Counter
from itertools import combinations
import json,math,re,time
from pathlib import Path
from multiprocessing import Pool
from functools import lru_cache
pairs=np.asarray(list(combinations(range(10),2)),dtype=np.int16)
U,V=pairs.T
STOP=set('a an the of in on at about are is was were as be had has have that this which who whom what how why when where what s by to and or from also than for with whose their his her it its he she did do does there into both same more first would was not only other known'.split())
def words(s):
    return re.findall('[a-z0-9]+',s.lower())
def grams(seq,k):return set(zip(*(seq[i:] for i in range(k))))
def strip(title):return re.sub(r'\s*\([^()]*\)\s*$','',title)
def key(seq):return ' '+' '.join(seq)+' '
def ratio(a,b):return len(a&b)/max(1,len(b))
def recall(a,b):return len(a&b)/max(1,len(a))
def prepare(row):
    ques=row['q']; docs=row['docs']
    q=words(ques);qstr=key(q);qs=set(q);qc=qs-STOP
    t=[words(s) for s,_ in docs];short=[words(strip(s)) for s,_ in docs]
    b=[words(v) for _,v in docs];ts=[key(x) for x in t];bs=[key(x) for x in b]
    tc=[set(x)-STOP for x in t];sc=[set(x)-STOP for x in short];bc=[set(x)-STOP for x in b]
    c=[Counter(x+y) for x,y in zip(t,b)];ds=[set(x) for x in c];dc=[a|z for a,z in zip(tc,bc)]
    df=Counter(w for s in ds for w in s)
    idf={w:math.log(11/(n+.5)) for w,n in df.items()}
    def total(a):return sum(idf[w] for w in sorted(a) if w in idf)
    q2=grams(q,2);q3=grams(q,3);q4=grams(q,4)
    big=[grams(x,2) for x in b];two=[grams(t[i],2)|big[i] for i in range(10)]
    titles=[key(x) for x in short]
    avg=sum(map(len,b))/10+sum(map(len,t))/10
    cmp=int((' or ' in qstr) or (' both ' in qstr) or ' same ' in qstr)
    loc=[];cl=[];cache=[]
    for i in range(10):
        title=t[i];body=b[i];x=ts[i];z=bs[i];h=tc[i];s=sc[i];d=dc[i];freq=c[i]
        bm=sum(idf[w]*(freq[w]*2.2)/(freq[w]+1.2*(.25+.75*(len(title)+len(body))/avg)) for w in sorted(qs&ds[i]))
        t2=grams(title,2);t3=grams(title,3);t4=grams(title,4)
        g3=grams(body,3);g4=grams(body,4)
        front=set(body[:24])-STOP
        primary=int(x in qstr);minor=int(titles[i] in qstr)
        weight=total(d&qc);common=len(d&qc)
        f=[bm,len(ds[i]&qs),common,weight,recall(qc,d),len(h&qc),total(h&qc),ratio(qc,h),recall(qc,h),
            len(title),len(body),len(h),len(short[i]),len(s),primary,minor,ratio(qc,s),len(s&qc),len(s-qc),
            total(h-qc),len(t2&q2),len(t3&q3),len(t4&q4),recall(t2,q2),len(big[i]&q2),len(g3&q3),len(g4&q4),
            len(qc&front),total(qc&front),sum(freq[w] for w in qc),len(body[:24]),len(q),cmp,
            len(d&qc-h),len((h&bc[i])&qc),len((qc&d)-front),total(qc&d-front),
            sum(1 for w in d&qc if df[w]==1),max([0]+[idf[w] for w in d&qc]),len(h-qc)]
        loc.append(f)
        cl.append(5*minor+total(qc&h)+weight+.5*len(q2&two[i]))
        cache.append((h,d,big[i],front))
    return q,qc,q2,bc,dc,sc,tc,bs,ts,titles,two,idf,loc,np.asarray(cl)
def relational(row,base):
    q,qc,q2,bc,dc,sc,tc,bs,ts,titles,two,idf,loc,cl=base
    def total(a):return sum(idf[w] for w in sorted(a) if w in idf)
    def arc(i,j):
        # Does passage i support the candidate named by j?
        s=sc[j];d=bc[i];u=tc[j]
        exact=int(ts[j] in bs[i]);minor=int(titles[j] in bs[i])
        return [exact,minor,ratio(d,u),ratio(d,s),len(s&d),len(u&d),len(s&d-qc),total(u&d-qc),
                total(u&d),int(bool(s) and s<=d),len(s-d),minor*int(loc[i][15]),minor*loc[i][3],
                minor*len(qc&tc[i]),minor*total(qc&dc[i]-dc[j]),int(bool(s-qc) and s-qc<=d)]
    joins=[];cov=[];rule=[]
    for i,j in pairs.tolist():
        x=dc[i];y=dc[j];left=arc(i,j);right=arc(j,i)
        joins.append([max(a,b) for a,b in zip(left,right)]+[min(a,b) for a,b in zip(left,right)])
        a=x&qc;b=y&qc;h=(tc[i]|tc[j])&qc
        cov.append([len(a|b),len(qc-a-b),total(a|b),min(len(a-b),len(b-a)),max(len(a-b),len(b-a)),
             min(total(a-b),total(b-a)),max(total(a-b),total(b-a)),len(a&b),total(a&b),len(h),total(h),
             len(tc[i]&tc[j]),len(q2&(two[i]|two[j])),len(q2&two[i]&two[j]),len(x&y-qc),total(x&y-qc),
             len(two[i]&two[j]-q2),len(x&y),len(tc[i]&tc[j]-qc),min(len(tc[i]&qc-tc[j]),len(tc[j]&qc-tc[i]))])
        rule.append(cl[i]+cl[j]+2*max(left[1],right[1])+total(a|b))
    return np.array(joins,np.float32),np.array(cov,np.float32),np.array(rule,np.float32)
def matrix(row):
    tic=time.perf_counter_ns()
    base=prepare(row);node=np.asarray(base[-2],np.float32);mid=time.perf_counter_ns()
    join,cov,rule=relational(row,base);end=time.perf_counter_ns()
    return node,join,cov,rule,mid-tic,end-tic
def get(split):
    with open('private/'+split+'.jsonl') as f:return [json.loads(x) for x in f]
def stage(split,n):
    with Pool(n) as pool:
        outputs=list(pool.imap(matrix,get(split),chunksize=32))
    node,j,c,r,ns,full=map(np.asarray,zip(*outputs))
    path=Path('private/'+split+'.npz')
    np.savez(path,node=node,join=j,cov=c,rule=r,ns=ns,full=full)
    print(split,node.shape,j.shape,c.shape,ns.mean()/1e6,full.mean()/1e6,flush=True)
if __name__=='__main__':
    import sys
    for name in sys.argv[2:]:stage(name,int(sys.argv[1]))
