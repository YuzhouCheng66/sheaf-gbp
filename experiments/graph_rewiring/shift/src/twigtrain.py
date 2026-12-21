from twigdata import *
import torch,twigneural
torch.set_num_threads(1);torch.set_num_interop_threads(1)
names=['orig','base','usage','rand','fosr','gtr','task1','taskG','shuffle']
def train(tag,seed,idxs):
 a,S,T,data,D,sd,nodes=gen(tag,seed)
 graphs,tms,links,order,tc=design(a,S,T,data,seed)
 orig=csgraph.shortest_path(csr_matrix(a),unweighted=True)
 X,Y,V,W,Z,U=data
 rows=[]
 # All graph variants share the draws and initialization; decorrelate method and execution order.
 for idx in np.random.default_rng(seed+45).permutation(idxs):
  name=names[idx];A=graphs[name]
  pred,metrics,forward=twigneural.fit(A,S,T,X,Y,V,W,Z,seed,D)
  z=geom(A,S,T,orig,D)
  # Eight operating points. Symmetric increments use the same held-out rows for every method.
  eye=np.eye(len(S))*.01
  pt=Z[:8,None,:]+np.r_[eye,-eye][None,:,:]
  dp=forward(pt.reshape(-1,len(S))).reshape(8,2,len(S),len(T))
  jac=[capacity((j[0]-j[1])/.02) for j in dp]
  cost=timing(forward,Z)
  row=dict(task=tag,seed=seed,method='sage',graph=name,graph_s=tms[name],us=cost,
       msg=2*z['logical']*16*D,hops=2*z['physical']*16*D,**z,**metrics,**scores(tag,U,pred,sd),
       **{k:np.mean([r[k]for r in jac])for k in jac[0]})
  rows.append(row)
  print(tag,seed,name,round(row['mse'],6),round(row['fit_s'],3),flush=True)
 return rows
if __name__=='__main__':
 group,idx,count=sys.argv[1:]
 todo=[(t,s)for t in (cases()[:9] if group=='syn' else cases()[9:]) for s in seeds[:3]]
 ans=[]
 for t,s in todo[int(idx)::int(count)]:ans+=train(t,s,list(range(len(names))))
 save(group+idx,ans)
