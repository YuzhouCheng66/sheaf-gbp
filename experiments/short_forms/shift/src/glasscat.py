from glassfit import *
from catboost import CatBoostClassifier
def train(x,y,b):
 p=(y.sum(0)+1.)/(len(y)+2);ok=np.ptp(y,0)>0
 clf=None
 if np.any(ok):
  clf=CatBoostClassifier(loss_function="MultiLogloss",iterations=120,depth=4,learning_rate=.06,l2_leaf_reg=3.,thread_count=1,random_seed=381907+b,allow_writing_files=False,verbose=False)
  clf.fit(x,y[:,ok].astype(int))
 def pred(X):
  r=np.tile(p,(len(X),1))
  if clf is not None:r[:,ok]=expit(np.asarray(clf.predict(X,prediction_type="RawFormulaVal",thread_count=1)).reshape(len(X),-1))
  return r
 return pred,int((~ok).sum())
def run(b,d,z):
 Y,mask,_=d;T=np.flatnonzero(~mask);Q=frozen(b)['pair']
 (call,o),ft=measure(lambda:train(counts(Y,Q),Y[:,T].reshape(len(Y),-1),b))
 Z,v,sec=z;assert np.array_equal(v,mask)
 return [metrics(b,'cat','pair',Q,Z[:,T].reshape(len(Z),-1),sec,counts(Z,Q),call,ft,0.,0.,'',0.,o)]
if __name__=='__main__':launch(run,'cat')
