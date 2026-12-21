from loomcore import *
main='split equal corr oas one dense first random pool nocross full norisk tie learned'.split()
def solve(Y,key,g,m):
 return fit(Y,key,g,'learned' if m=='learned'else 'half','split' if m=='learned'else m)
def run(b):
 Y=bits(train[b,:64]);C,T=np.flatnonzero(mask[b]),np.flatnonzero(~mask[b])
 rows=[]
 for m in main:
  M=solve(Y,key,16,m);np.linalg.cholesky(M['L'])
  A=design(M,C,T,40);D=pc.design(M['L'],C,T,40)
  assert np.array_equal(A,D) or m=='equal'
  rows.append(dict(rep=b,method=m,queries=strq(A),w1=M['w'][0],w2=M['w'][1],wx=M['w'][2],cap=M['cap']))
 return rows
if __name__=='__main__':
 train,_,mask,key=panel()
 collect('plan',range(len(train)),run)
