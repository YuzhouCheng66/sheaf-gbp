"""Post-diagnostic force-allocation study. Run on CPU via python3 -u effort.py.

No previously recorded output is modified. The nominal aggregate, sensor
model, quantizer and feedback gains are held fixed on every panel.
"""
from dataclasses import replace,asdict
from pathlib import Path
import json
import math
import numpy as np
import control as sim
from control import ROOT,Policy,Panel,setup,build,communicate,torch,env
from team import tables
from summarize import paired,stats

FROZEN=json.loads((ROOT/'frozen.json').read_text())
BASE=Policy(**FROZEN['policies']['couple'])
TREE=replace(BASE,mode='tree',bits=32)
SEEDS=(54318347,54327227)
BATCH=128
OUT=ROOT/'effort'
MAX_SWEEPS=3
COLUMNS=FROZEN['columns']+['mean_command_norm','mean_preclip_norm',
                          'command_squared_time','preclip_squared_time','peak_preclip_norm']


def source_matrices(A,G):
    n=len(A)
    F=np.zeros((2*n,2*n))
    Z=np.zeros((n,2*n))
    for j in range(n):
        sl=slice(2*j,2*j+2)
        F[sl,sl]=G[:2,sl]
        Z[j,sl]=G[2,sl]-A[j,:,2]@G[:2,sl]
    return F,Z


def source_geometry(A,j,helpers):
    """Base lift plus all force redistributions with zero net wrench."""
    n=len(A)
    assert len(helpers)>0 and j not in helpers
    assert len(set(helpers))==len(helpers)
    # Columns of T apply opposite forces at j and a receiver.
    T=np.zeros((2*n,2*len(helpers)))
    for p,i in enumerate(helpers):
        T[2*i:2*i+2,2*p:2*p+2]=np.eye(2)
        T[2*j:2*j+2,2*p:2*p+2]=-np.eye(2)
    r=A.reshape(-1,3)[:,2]@T
    assert np.linalg.norm(r)>1.e-8
    base=T@(r/(r@r))
    Vh=np.linalg.svd(r.reshape(1,-1),full_matrices=True)[2]
    return base,T@Vh[1:].T


def design_moments(F,Z,S):
    return (float(np.sum((F@S)*F)),F@S@Z.T,Z@S@Z.T)


def objective(L,mom):
    c,K,V=mom
    return float(c+2*np.sum(L*K)+np.sum((L@V)*L))


def lift(support,mom,geometry,joint=True):
    """Globally optimal linear lifting, conditional on this support.

    If joint=False solve each source separately, omitting cross-source terms.
    """
    _,K,V=mom
    n=len(support)
    slots=[geometry[j,s] for j,s in enumerate(support)]
    base=np.stack([s[0] for s in slots],axis=1)
    owner=np.repeat(np.arange(n),[s[1].shape[1] for s in slots])
    null=np.hstack([s[1] for s in slots])
    if joint:
        W=V
        cross=K
    else:
        # The unassisted source contributes only on its own handle.
        W=np.diag(np.diag(V))
        cross=K*np.repeat(np.eye(n),2,axis=0)
    gram=(null.T@null)*W[np.ix_(owner,owner)]
    rhs=np.sum(null*(cross+base@W)[:,owner],axis=0)
    alpha=np.linalg.solve((gram+gram.T)*.5,-rhs)
    lift_matrix=base+(null*alpha[None,:])@np.eye(n)[owner]
    # Audit stationarity on each admissible nullspace direction.
    gradient=np.sum(null*(cross+lift_matrix@W)[:,owner],axis=0)
    assert np.max(abs(gradient))<1.e-9
    return lift_matrix,objective(lift_matrix,mom)


def search(start,mom,geometry,nb):
    """Coordinate descent on the destination of each scalar packet."""
    supp=list(start)
    current,minimum=lift(supp,mom,geometry)
    history=[minimum]
    for _ in range(MAX_SWEEPS):
        changed=False
        for j in range(len(nb)):
            chosen=supp[j]
            for i in sorted(nb[j]):
                trial=list(supp)
                trial[j]=(i,)
                candidate,value=lift(trial,mom,geometry)
                if value<minimum-1.e-13:
                    chosen=(i,)
                    current,minimum=candidate,value
            if chosen!=supp[j]:
                supp[j]=chosen
                changed=True
        history.append(minimum)
        if not changed:
            break
    return supp,current,history


def wire(A,G,F,Z,L,support,obs,nb):
    """Compile the lift to one scalar packet per chosen source/receiver pair."""
    n=len(A)
    enc,dec,edges,radii=[],[],[],[]
    sd=np.sqrt(np.diag(Z@obs@Z.T))
    for j,helpers in enumerate(support):
        for i in helpers:
            assert i in nb[j]
            opposite=np.zeros(2*n)
            opposite[2*i:2*i+2]=L[2*i:2*i+2,j]
            opposite[2*j:2*j+2]=-L[2*i:2*i+2,j]
            enc.append(Z[j])
            dec.append(opposite)
            edges.append((j,i))
            radii.append(BASE.spread*sd[j])
    E=np.stack(enc)
    D=np.stack(dec,axis=1)
    M=F+D@E
    assert np.max(abs(M-(F+L@Z)))<1.e-9
    assert np.max(abs(A.reshape(-1,3).T@M-G))<1.e-9
    return (F,E,D,np.asarray(radii),np.asarray(edges),np.ones(len(edges),dtype=int))


def design(panel):
    cfg,b,nb,A,_,_,_,sd=setup(panel)
    G,_,obs,_,_=tables(panel,BASE,cfg,A,sd)
    H=A.reshape(-1,3)
    C=np.diag([1.,1.,2.5**2])*BASE.prior**2
    noise=obs-H@C@H.T
    assert np.linalg.eigvalsh(noise).min()>0.
    F,Z=source_matrices(A,G)
    full_mom=design_moments(F,Z,obs)
    noise_mom=design_moments(F,Z,noise)
    far=[]
    geometry={}
    for j,neigh in enumerate(nb):
        for i in sorted(neigh):
            geometry[j,(i,)]=source_geometry(A,j,(i,))
        far.append((max(sorted(neigh),key=lambda i:np.linalg.norm(b[i]-b[j])),))
    original=np.stack([geometry[j,s][0] for j,s in enumerate(far)],axis=1)
    pair,_=lift(far,full_mom,geometry,joint=False)
    # Independently check the closed form for the pairwise surrogate.
    for j,(i,) in enumerate(far):
        arm=A[i,:,2]-A[j,:,2]
        w=full_mom[1][2*j:2*j+2,j]/(2*full_mom[2][j,j])
        analytical=w+arm*(1.-arm@w)/(arm@arm)
        assert np.max(abs(analytical-pair[2*i:2*i+2,j]))<1.e-8
    fixed,fixed_value=lift(far,full_mom,geometry)
    chosen,free,path=search(far,full_mom,geometry,nb)
    noise_chosen,noise_free,noise_path=search(far,noise_mom,geometry,nb)
    # Add a second neighbor, retaining the first and charging both copies.
    two=[]
    for j,(i,) in enumerate(chosen):
        others=sorted(k for k in nb[j] if k!=i)
        s=(i,max(others,key=lambda k:np.linalg.norm(b[k]-b[j]))) if others else (i,)
        two.append(s)
        geometry[j,s]=source_geometry(A,j,s)
    split,split_value=lift(two,full_mom,geometry)
    assert split_value<=path[-1]+1.e-10
    assert path[-1]<=fixed_value+1.e-10
    assert fixed_value<=min(objective(original,full_mom),objective(pair,full_mom))+1.e-10
    choices={'original':(far,original),'pair':(far,pair),'joint':(far,fixed),
             'selected':(chosen,free),'noise':(noise_chosen,noise_free),'two':(two,split)}
    policies={}
    audit={'selected_objective_trace':path,'noise_objective_trace':noise_path,'modes':{}}
    for name,(support,L) in choices.items():
        model=wire(A,G,F,Z,L,support,obs,nb)
        policies[name]=(BASE,model)
        audit['modes'][name]=dict(support=[list(s) for s in support],
            expected_correction_squared=BASE.kp**2*objective(L,full_mom),
            expected_correction_noise_squared=BASE.kp**2*objective(L,noise_mom),
            bits_per_tick=BASE.bits*len(model[1]),
            max_wrench_error=float(np.max(abs(H.T@(F+L@Z)-G))))
    # Use the exact original operator as the recorded baseline.
    old=build(panel,BASE)
    for a,bval in zip(old,policies['original'][1]):
        assert np.allclose(a,bval,rtol=1.e-8,atol=1.e-11)
    policies['original']=(BASE,old)
    policies['tree']=(TREE,build(panel,TREE))
    return policies,audit


@torch.inference_mode()
def run(panel,spec,model,seed):
    """Pinned closed loop, with preclip and commanded force diagnostics."""
    cfg,b,_,_,allocator,_,_,sd=setup(panel)
    assert cfg.collision_substeps==4
    ref_force=sim.reference(allocator)
    scene=sim.scenarios(panel,BATCH)
    state=scene.state0.clone()
    initial,gain,additive,eps=sim.draws(panel,seed,BATCH)
    state+=torch.from_numpy(initial.astype(np.float32))
    assert not env.collision_mask(state,scene,cfg).any()
    eps=np.einsum('tbni,nij->tbnj',eps,sd) if panel.noise else np.zeros_like(eps)
    tau=spec.tau_scale/math.sqrt(spec.kp)
    active=np.ones(BATCH,dtype=bool)
    dwell=torch.zeros(BATCH,dtype=torch.long)
    out=np.zeros((BATCH,len(COLUMNS)))
    for t in range(sim.LIMIT):
        ref=sim.STATES[min(t,sim.H)]
        y=sim.measure(state.numpy().astype(float),ref,b,tau,eps[t])
        correction=communicate(y,model,spec).reshape(BATCH,-1,2)
        body=ref_force[t]-spec.kp*correction
        force=sim.rotate(body,math.cos(ref[2]),math.sin(ref[2]))
        applied=force*gain+additive[t]
        norm=np.linalg.norm(applied,axis=-1,keepdims=True)
        out[:,8]+=active*np.linalg.norm(force,axis=-1).mean(axis=1)
        out[:,9]+=active*norm[:,:,0].mean(axis=1)
        out[:,10]+=active*np.sum(force**2,axis=(1,2))*cfg.dt
        out[:,11]+=active*np.sum(applied**2,axis=(1,2))*cfg.dt
        out[:,12]=np.maximum(out[:,12],active*norm[:,:,0].max(axis=1))
        applied=applied/np.maximum(1.,norm/cfg.max_force)
        nxt=env.step_dynamics(state,torch.from_numpy(applied.astype(np.float32)),cfg)
        contact=env.transition_collision_mask(state,nxt,scene,cfg).numpy()&active
        out[:,0]+=active
        out[:,1]+=contact
        out[:,3]+=active*(np.sum(applied**2,axis=(1,2))*cfg.dt)
        out[:,4]+=active*np.mean(norm[:,:,0]>cfg.max_force,axis=1)
        out[:,5]+=active*np.sum((state.numpy()[:,:3]-ref[:3])**2,axis=1)
        state=torch.where(torch.from_numpy(active&~contact)[:,None],nxt,state)
        active &= ~contact
        if t+1>=sim.H:
            dwell,done=env.update_goal_dwell(state,scene,cfg,dwell)
            success=done.numpy()&active
            out[:,2]+=success
            active &= ~success
        if not active.any():
            break
    out[:,6]=out[:,0]*len(model[1])*spec.bits
    out[:,7]=out[:,0]*len(model[4])
    out[:,8:10]/=out[:,0:1]
    return out


def paired_effort(left,right,mask=None):
    if mask is None:
        mask=(left[:,2]>0)&(right[:,2]>0)
    result={'joint_successes':int(mask.sum())}
    if not mask.any():
        return result
    a,b=left[mask],right[mask]
    for j in [3,8,9,10,11,12]:
        diff=a[:,j]-b[:,j]
        se=float(diff.std(ddof=1)/np.sqrt(len(diff))) if len(diff)>1 else None
        result[COLUMNS[j]]=dict(original_mean=float(a[:,j].mean()),
            candidate_mean=float(b[:,j].mean()),original_sum=float(a[:,j].sum()),
            candidate_sum=float(b[:,j].sum()),mean_saving=float(diff.mean()),
            se=se,interval=[float(diff.mean()-1.96*se),float(diff.mean()+1.96*se)]
            if se is not None else None,relative_saving=float(diff.sum()/a[:,j].sum()))
    return result


def summarize(group):
    info={}
    common=np.logical_and.reduce([v[:,2]>0 for v in group.values()])
    for name,y in group.items():
        info[name]=stats(y)
        info[name].update(mean_command_norm=float(np.mean(y[:,8])),
            mean_preclip_norm=float(np.mean(y[:,9])),
            all_success_effort=paired_effort(group['original'],y,common),
            effort=paired_effort(group['original'],y))
    return info


def main():
    OUT.mkdir(exist_ok=True)
    records={}
    summary={}
    audit={}
    npz={}
    for idx,params in enumerate(FROZEN['panels']):
        p=Panel(**params)
        policies,audit[p.name]=design(p)
        group={}
        for label,(spec,model) in policies.items():
            batches=[]
            for rep,start in enumerate(SEEDS):
                seed=start+idx*2081
                x=run(p,spec,model,seed)
                if idx==0 and rep==0 and label in ('original','tree'):
                    old=sim.rollout(p,spec,seed,BATCH)
                    assert np.allclose(x[:,:8],old,atol=1.e-8)
                assert np.isfinite(x).all()
                batches.append(x)
            group[label]=np.vstack(batches)
            npz[p.name+'__'+label]=group[label]
        records[p.name]=group
        summary[p.name]=summarize(group)
        print('panel',p.name,{k:int(y[:,2].sum()) for k,y in group.items()},flush=True)
    labels=list(next(iter(records.values())))
    pooled={k:np.vstack([g[k] for g in records.values()]) for k in labels}
    summary['pooled']=summarize(pooled)
    changes={}
    for k in labels:
        changes[k]=paired([g[k][:,2]-g['original'][:,2] for g in records.values()])
        paired_value=summary['pooled'][k]['effort']
        print('pooled',k,'success',int(pooled[k][:,2].sum()),
              'joint',paired_value['joint_successes'],
              'effort',paired_value['force_energy'],flush=True)
    np.savez_compressed(OUT/'episodes.npz',**npz)
    result=dict(seeds=SEEDS,batch=BATCH,panel_stride=2081,columns=COLUMNS,
                numpy=np.__version__,torch=str(torch.__version__),
                feedback=asdict(BASE),stats=summary,success_change=changes)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (OUT/'design.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
