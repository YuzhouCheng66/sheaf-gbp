"""Pinned, vectorized closed-loop transport benchmark. Run via local_env.sh."""
from __future__ import annotations
import json, math, os, sys, time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'/'src'))
from piano_movers.config import EnvConfig,HANDLE_LAYOUT_PARAMETRIC_T_V3
from piano_movers import env
from team import MODES,build_team,tree_control
FIXTURE = ROOT/'vendor/tests/fixtures/single_slit_T_executable_teacher_0p720'
META = json.loads(Path(str(FIXTURE)+'.json').read_text())
ARCHIVE = np.load(str(FIXTURE)+'.rollout.npz')
STATES = ARCHIVE['states'].astype(float)
WRENCH = ARCHIVE['realized_wrenches'].astype(float)
H = len(WRENCH)
LIMIT=H+15
J = np.array([[0.,-1.],[1.,0.]])


@dataclass(frozen=True)
class Panel:
    name: str
    n: int=12
    gap: float=.720
    radius: float=.40
    noise: float=.001
    ratio: float=3.
    force_noise: float=.030
    force_bias: float=.009
    gain: float=.03
    initial: float=1.
    corr: float=0.
    shared: float=0.
    pulse: float=0.
    rotation: float=0.


@dataclass(frozen=True)
class Policy:
    mode: str
    kp: float=40.
    tau_scale: float=1.5
    prior: float=.006
    bits: int=8
    edge: float=1.
    spread: float=3.0
    coding: str="tread"


def setup(panel):
    cfg=EnvConfig(**{**META['env_config'],'n_agents':panel.n,
                     'comm_radius':panel.radius,
                     'max_steps':LIMIT,'handle_layout':HANDLE_LAYOUT_PARAMETRIC_T_V3})
    b=env.contact_points(cfg).numpy().astype(float)
    edge=env.radius_edges(cfg,device='cpu').numpy().tolist()
    nb=[[] for _ in b]
    for i,j in edge:
        nb[i].append(j)
        nb[j].append(i)
    # Each block takes a translational and a rotational look-ahead error
    # to the attached handle's planar error, in the nominal body frame.
    A=np.tile(np.eye(3)[:2],(panel.n,1,1))
    A[:,:,2]=b@J.T
    stacked=A.reshape(-1,3)
    L=stacked@np.linalg.inv(stacked.T@stacked)
    B=(L@np.diag([cfg.mass,cfg.mass,cfg.inertia])).reshape(panel.n,2,3)
    # Calibrated sensor directions are fixed within a panel.
    angles=np.arange(panel.n)*math.pi*(3-math.sqrt(5))+panel.rotation
    u=np.stack([np.cos(angles),np.sin(angles)],1)
    sd=np.stack([u,panel.ratio*(u@J.T)],1)*max(panel.noise,1e-6)
    return cfg,b,nb,A,L,B,u,sd


def reference(L):
    world=(WRENCH[:,0]+1j*WRENCH[:,1])*np.exp(-1j*STATES[:-1,2])
    body=np.column_stack([world.real,world.imag,WRENCH[:,2]])
    feed=(body@L.T).reshape(H,-1,2)
    return np.pad(feed,((0,LIMIT-H),(0,0),(0,0)))


def source_rows(i,neigh,A,R,B,C,u,mode):
    """Offline receiver-specific directions, one independent source per row."""
    rows={j:u[j].copy() for j in neigh}
    if mode=='common':
        return {j:np.array([1.,0.]) for j in neigh}
    if mode=='axial':
        return {j:(J@(A[i,:,2]-A[j,:,2]))/
                np.linalg.norm(A[i,:,2]-A[j,:,2]) for j in neigh}
    if mode=='sensor':
        return rows
    def add(j):
        h=rows[j]@A[j]
        return np.outer(h,h)/(rows[j]@R[j]@rows[j])
    own=np.linalg.inv(C)+A[i].T@np.linalg.solve(R[i],A[i])
    info=own+sum(add(j) for j in neigh)
    for _ in range(3):
        for j in neigh:
            info-=add(j)
            D=np.linalg.inv(info)
            # Scalar Gaussian conditioning. F_i is the force sensitivity
            # excluding the common scalar gain kp. Maximize expected
            # reduction in squared force error by a 2D Rayleigh quotient.
            Q=R[j]+A[j]@D@A[j].T
            sensitivity=B[i] if mode!='trace' else np.eye(3)
            L=sensitivity@D@A[j].T
            invroot=np.linalg.inv(np.linalg.cholesky(Q))
            _,vectors=np.linalg.eigh(invroot@L.T@L@invroot.T)
            r=invroot.T@vectors[:,-1]
            rows[j]=r/np.linalg.norm(r)
            info+=add(j)
    return rows


def build(panel,spec):
    """Return factored local operators. No remote raw input bypasses the packets."""
    cfg,b,nb,A,L,B,u,sd=setup(panel)
    n=panel.n
    if spec.mode in MODES:
        return build_team(panel,spec,cfg,b,nb,A,L,sd)
    R=sd.transpose(0,2,1)@sd
    C=np.diag([1.,1.,2.5**2])*spec.prior**2
    local=np.zeros((2*n,2*n))
    enc_rows,dec_blocks,scales,edges=[],[],[],[]
    widths=[]
    for i in range(n):
        neigh=nb[i]
        target=slice(2*i,2*i+2)
        if spec.mode=='open':
            continue
        if spec.mode=='central':
            neigh=[j for j in range(n) if j!=i]
        if spec.mode=='local':
            neigh=[]
        rankone=spec.mode in ('directed','matched','common','sensor','axial','trace')
        if rankone:
            rows=source_rows(i,neigh,A,R,B,C,u,spec.mode)
        infos=[np.linalg.inv(C)]
        nat=[np.linalg.solve(R[i],A[i]).T]
        infos.append(nat[0]@A[i])
        maps=[A[i]]
        covs=[R[i]]
        for j in neigh:
            # Each packet is a source-local deterministic projection,
            # with a range computed before the episode from its covariance.
            if spec.mode=='diag':
                # Scalar marginals of a local Gaussian observation model,
                # integrating each unknown nuisance coordinate under C.
                V=R[j]+A[j]@C@A[j].T
                W=np.stack([np.linalg.solve(V-C[k,k]*np.outer(A[j,:,k],A[j,:,k]),A[j,:,k])
                            for k in range(3)])
                info=np.diag(np.diag(W@A[j]))
                # Pre-scaled coordinate information terms.
                S=np.eye(3)
            else:
                W=rows[j][None,:] if rankone else np.eye(2)
                model=A[i] if spec.mode=='raw' else A[j]
                maps.append(W@model)
                covs.append(W@R[j]@W.T)
                S=np.linalg.solve(covs[-1],maps[-1]).T
                info=S@maps[-1]
            infos.append(spec.edge*info)
            nat.append(spec.edge*S)
            M=np.zeros((len(W),2*n))
            M[:,2*j:2*j+2]=W
            enc_rows.append(M)
            edges.append((j,i))
            widths.append(len(W))
            scales.extend(spec.spread*np.sqrt(np.diag(W@(A[j]@C@A[j].T+R[j])@W.T)))
        if spec.mode=='matched':
            # Independent full Gaussian observation conditioning route.
            assert spec.edge==1.
            Y=np.vstack(maps)
            D=Y@C@Y.T
            offset=0
            for c in covs:
                q=slice(offset,offset+len(c))
                D[q,q]+=c
                offset+=len(c)
            W=B[i]@C@Y.T@np.linalg.inv(D)
        else:
            W=B[i]@np.linalg.solve(sum(infos),np.hstack(nat))
        local[target,target]=W[:,:2]
        D=np.zeros((2*n,W.shape[1]-2))
        D[target]=W[:,2:]
        dec_blocks.append(D)
    E=np.vstack(enc_rows) if enc_rows else np.empty((0,2*n))
    F=np.hstack(dec_blocks) if dec_blocks else np.empty((2*n,0))
    assert E.shape[0]==F.shape[1] and len(scales)==len(E)
    # Layout returned for audit, no ordering or indices transmitted online.
    return local,E,F,np.array(scales),np.array(edges,dtype=int),np.array(widths,dtype=int)


def communicate(y,model,spec):
    if spec.mode=="tree":
        return tree_control(y,model[-1])
    local,E,F,radius,_,_=model
    if not len(E):
        return y@local.T
    z=y@E.T
    if spec.bits==32:
        decoded=z.astype(np.float32).astype(float)
    elif spec.coding=="gaussian":
        # Centroids of a symmetric optimum four-level Gaussian quantizer.
        assert spec.bits==2
        decoded=radius*np.where(z>=0.,1.,-1.)*np.where(np.abs(z/radius)<.98159883,.45278004,1.51041761)
    elif spec.coding=="rise":
        half=2**(spec.bits-1)
        decoded=(np.clip(np.floor(z/radius*half),-half,half-1)+.5)*(radius/half)
    else:
        levels=2**(spec.bits-1)-1
        decoded=np.rint(np.clip(z/radius,-1.,1.)*levels)*(radius/levels)
    return y@local.T+decoded@F.T


def scenarios(panel,batch):
    def tile(v):
        return torch.tensor(v,dtype=torch.float32)[None].expand(batch,-1)
    case=META['case']
    return env.PianoBatch(tile(STATES[0]),tile(case['goal']),tile(case['wall_x']),
                          tile(case['gap_y']),tile([panel.gap/2]*2),tile(case['source']))


def draws(panel,seed,batch):
    rng=np.random.default_rng(seed)
    shape=(LIMIT,batch,panel.n,2)
    initial=rng.standard_normal((batch,6))*np.array([.006,.006,.016,.015,.015,.035])*panel.initial
    gain=1+panel.gain*rng.standard_normal((batch,panel.n,1))
    additive=panel.force_noise*rng.standard_normal(shape)+panel.force_bias*rng.standard_normal(shape[1:])
    sensor=rng.standard_normal(shape)
    if panel.shared:
        sensor=math.sqrt(1-panel.shared)*sensor+math.sqrt(panel.shared)*rng.standard_normal((LIMIT,batch,1,2))
    if panel.pulse:
        for t in (35,46,61):
            additive[t]+=rng.standard_normal((batch,1,2))*panel.pulse/panel.n
    if panel.corr:
        alpha=panel.corr
        for t in range(1,LIMIT):
            sensor[t]=alpha*sensor[t-1]+math.sqrt(1-alpha**2)*sensor[t]
    return initial,gain,additive,sensor


def rotate(v,c,s):
    return np.stack([c*v[...,0]-s*v[...,1],s*v[...,0]+c*v[...,1]],-1)


def measure(x,ref,b,tau,noise):
    """Noisy handle-only sensor. Observation function sees ground truth, policy does not."""
    c,s=math.cos(ref[2]),math.sin(ref[2])
    angle=x[:,2:3]-ref[2]
    current=rotate(b,np.cos(angle),np.sin(angle))
    dp=rotate(x[:,:2]-ref[:2],c,-s)[:,None,:]+current-b
    dv=rotate(x[:,3:5]-ref[3:5],c,-s)[:,None,:]+(
        x[:,None,5:6]*current-ref[5]*b)@J.T
    look=dp+tau*(dv-ref[5]*(dp@J.T))
    return (look+noise).reshape(len(x),-1)


@torch.inference_mode()
def rollout(panel,spec,seed,batch,substeps=4):
    from dataclasses import replace
    cfg,b,nb,A,L,B,u,sd=setup(panel)
    cfg=replace(cfg,collision_substeps=substeps)
    model=build(panel,spec)
    nominal=reference(L)
    scene=scenarios(panel,batch)
    state=scene.state0.clone()
    initial,gain,additive,eps=draws(panel,seed,batch)
    state+=torch.from_numpy(initial.astype(np.float32))
    if env.collision_mask(state,scene,cfg).any():
        raise ValueError('initial collision')
    eps=np.einsum('tbni,nij->tbnj',eps,sd) if panel.noise else np.zeros_like(eps)
    tau=spec.tau_scale/math.sqrt(spec.kp)
    active=np.ones(batch,dtype=bool)
    dwell=torch.zeros(batch,dtype=torch.long)
    out=np.zeros((batch,8),dtype=float)
    for t in range(LIMIT):
        ref=STATES[min(t,H)]
        y=measure(state.numpy().astype(float),ref,b,tau,eps[t])
        correction=communicate(y,model,spec).reshape(batch,-1,2)
        f_b=nominal[t]-spec.kp*correction
        force=rotate(f_b,math.cos(ref[2]),math.sin(ref[2]))
        applied=force*gain+additive[t]
        norm=np.linalg.norm(applied,axis=-1,keepdims=True)
        applied=applied/np.maximum(1.,norm/cfg.max_force)
        force_tensor=torch.from_numpy(applied.astype(np.float32))
        nxt=env.step_dynamics(state,force_tensor,cfg)
        contact=env.transition_collision_mask(state,nxt,scene,cfg).numpy()&active
        out[:,0]+=active
        out[:,1]+=contact
        out[:,3]+=active*(np.sum(applied**2,axis=(1,2))*cfg.dt)
        out[:,4]+=active*np.mean(norm[:,:,0]>cfg.max_force,axis=1)
        out[:,5]+=active*np.sum((state.numpy()[:,:3]-ref[:3])**2,axis=1)
        state=torch.where(torch.from_numpy(active&~contact)[:,None],nxt,state)
        active &= ~contact
        if t+1>=H:
            dwell,done=env.update_goal_dwell(state,scene,cfg,dwell)
            success=done.numpy()&active
            out[:,2]+=success
            active &= ~success
        if not active.any():
            break
    out[:,6]=out[:,0]*len(model[1])*spec.bits
    out[:,7]=out[:,0]*len(model[4])
    return out
