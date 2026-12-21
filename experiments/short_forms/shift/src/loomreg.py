from loomscore import *
from glasscat import train as traincat
from glassreg import cv,logistic
def run(b):
 Q=orders[b];T=np.flatnonzero(~mask[b]);Y=bits(train[b,:64]);Z=bits(test[b])
 out=[];X=Y[:,Q];y=Y[:,T]
 for m in ('ridge','logit','cat'):
  if m=='cat':
   (fn,o),ft=measure(lambda:traincat(X,y,b))
   size=''
  else:
   (B,h,o),ft=measure(lambda:cv(X,y)if m=='ridge'else logistic(X,y),3)
   fn=lambda x:expit(x@B+h) if m=='logit'else (x@B+h).clip(0,1)
   size=B.nbytes+h.nbytes
  out.append(score(b,m,'split',Q,T,Z,fn,ft,0.,0.,size,0.,o))
 return out
if __name__=='__main__':
 train,_,mask,key=panel();orders=planmap();test=panel('eval')[0]
 collect('reg',range(len(train)),run)
