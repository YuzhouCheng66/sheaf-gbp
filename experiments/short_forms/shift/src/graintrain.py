"""All registered model forecasts from training rows alone."""
from graincore import *
def run(z):
 Y,h,l=sample(z)
 (M,A,p),ft=measure(lambda:getfit(Y,h),3)
 ix,vt=measure(lambda:tune(Y,h,4,True))
 d,gt=measure(lambda:train_only(Y,h))
 gap,lt=measure(lambda:loo(p,True)-loo(p,False))
 assert p['bits']==48 and len(p['J'])==80
 return [dict(**base(z),queries=strq(A),prompt=l[p['J']].sum(),**dict(zip('c r nullc nullr oasc oasr'.split(),ix)),
  **dict(zip('gain extra uncentered align observed tax clip'.split(),d)),gate=int(min(d[:2])>.001),loo=int(gap>.001),gap=gap,fit_s=ft,grid_s=vt,gate_s=gt,loo_s=lt)]
if __name__=='__main__':collect('train',run)
