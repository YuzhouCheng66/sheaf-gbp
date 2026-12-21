"""Nominal local linearization, rank audit and matched-operator checks."""
import json,sys
from pathlib import Path
import numpy as np
from control import Policy,Panel,ROOT,setup,build,reference,H,STATES,env,torch
from team import tables,tree_plan

def dynamics(panel,spec):
    cfg,b,nb,A,L,B,u,sd=setup(panel)
    G,D,obs,P,h=tables(panel,spec,cfg,A,sd)
    dt=cfg.dt
    Hm=A.reshape(-1,3)
    if spec.mode=='tree':
        M=L@G
    else:
        base,E,F=build(panel,spec)[:3]
        M=base+F@E
    Q=np.linalg.solve(D,Hm.T@M@Hm)
    damping=np.diag([1-cfg.linear_damping*dt]*2+[1-cfg.angular_damping*dt])
    kp=spec.kp
    tau=spec.tau_scale/np.sqrt(kp)
    U=-dt*kp*damping@Q
    V=damping+tau*U
    op=np.block([[np.eye(3)+dt*U,dt*V],[U,V]])
    return dict(gain_norm=np.linalg.norm(Q,2),
                radius=max(abs(np.linalg.eigvals(op))),
                calibration_error=np.linalg.norm(Q-np.eye(3),2))

def audit(panel,spec):
    from dataclasses import replace
    cfg,b,nb,A,L,B,u,sd=setup(panel)
    G,D,obs,P,h=tables(panel,spec,cfg,A,sd)
    Hm=A.reshape(-1,3)
    modes={}
    for name in ['couple','factor','densewire','near']:
        alt=replace(spec,mode=name)
        base,E,F,radius,edges,widths=build(panel,alt)
        # One selected true radius neighbor per source.
        assert all(i in nb[j] for j,i in edges) and len(edges)==panel.n
        assert all(np.count_nonzero(E[np.arange(len(E))//widths[0]==j,:2*j])==0
                   and np.count_nonzero(E[np.arange(len(E))//widths[0]==j,2*j+2:])==0
                   for j in range(panel.n))
        M=base+F@E
        err=np.max(abs(Hm.T@M-G))
        modes[name]=float(err)
        assert err<1e-9
    mrows=[]
    variances=[]
    for j in range(panel.n):
        row=np.r_[-A[j,:,2],1.] @ G[:,2*j:2*j+2]
        mrows.append(np.linalg.norm(row))
        ix=slice(2*j,2*j+2)
        variances.append(row@np.linalg.solve(np.linalg.inv(obs)[ix,ix],row))
    assert min(mrows)>1e-10
    return dict(least_row=min(mrows),max_row=max(mrows),
                least_conditional_variance=min(variances),
                rankone_residual=modes,edge_count=sum(map(len,nb))//2,
                tree_rounds=2*tree_plan(nb)[1],max_reference_force=float(
                 np.linalg.norm(reference(L),axis=-1).max()))

def reference_check():
    cfg,b,nb,A,L,B,u,sd=setup(Panel('main'))
    from control import rotate
    import math
    body=reference(L)
    x=torch.tensor(STATES[:1],dtype=torch.float32)
    errors=[]
    for t in range(H):
        f=rotate(body[t],math.cos(STATES[t,2]),math.sin(STATES[t,2]))
        x=env.step_dynamics(x,torch.tensor(f[None],dtype=torch.float32),cfg)
        errors.append(np.max(abs(x.numpy()-STATES[t+1])))
    return float(max(errors))

def main():
    plan=json.loads((ROOT/'frozen.json').read_text())
    cases={}
    for p in plan['panels']:
        panel=Panel(**p)
        arms={k:Policy(**v) for k,v in plan['policies'].items()}
        item=dict(rank=audit(panel,arms['couple']),
                  linear={m:dynamics(panel,arms[m]) for m in
                   ('couple','tree','local','raw','diag','directed','full','local_team')})
        cases[panel.name]=item
        print(panel.name, 'diag',item['linear']['diag'],'rank',item['rank'])
    result=dict(reference_max_abs=reference_check(),cases=cases)
    (ROOT/'diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__': main()
