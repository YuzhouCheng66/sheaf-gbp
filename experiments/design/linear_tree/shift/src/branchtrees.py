from branchbase import *
from sklearn.ensemble import HistGradientBoostingRegressor
i=int(sys.argv[1]);split=i%2;j=i//2
X,Y,x,y,_=robot(split)
def z(a):return a.reshape(len(a),-1)
tic=time.perf_counter()
m=HistGradientBoostingRegressor(max_iter=250,learning_rate=.07,l2_regularization=.001,max_leaf_nodes=31,random_state=53,early_stopping=False).fit(z(X),Y[:,j])
fit=time.perf_counter()-tic
tic=time.perf_counter();h=m.predict(z(x));secs=time.perf_counter()-tic
put('hgb'+str(i),[dict(split=split,j=j,mse=np.mean((h-y[:,j])**2),fit=fit,decode_batch_us=secs*1e6/len(y))])
