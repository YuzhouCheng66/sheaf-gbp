from pulsefixed import *
def run(tag,b,n):
 Y,h=query(tag,b,n)
 (M,A,p),t=measure(lambda:getfit(Y,h),3)
 J=p['J'];I=h['I'];G=M['L'][np.ix_(J,J)];K=M['L'][np.ix_(J,I)]
 gap=abs(np.linalg.solve(G,K)-p['B']).max()
 assert gap<1.e-8
 ix,tv=measure(lambda:tune(Y,h,4))
 D,tg=measure(lambda:train_only(Y,h))
 W=path(p,False)[ix[1]]
 pred=min(D[:2])>.001
 diff=loo(p,True)-loo(p,False)
 return [dict(tag=tag,rep=b,n=n,queries=strq(A),bits=p['bits'],raw=len(J),c=ix[0],r=ix[1],gate=int(pred),loo=int(diff>.001),loo_gap=diff,**dict(zip('gain extra uncentered align observed tax clip'.split(),D)),fit_s=t,tune_s=tv,gate_s=tg,gap=gap)]
if __name__=='__main__':launch('frozen',run,True)
