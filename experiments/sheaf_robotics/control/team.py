"""Source-wise Gaussian control with local actuation and a scalar force couple."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from core import pullback

MODES={'couple','factor','densewire','local_team','missing','near','uncalibrated','tree','yawblind','shared_axis','pca'}


def tables(panel,spec,cfg,A,sd):
    n=panel.n
    H=A.reshape(-1,3)
    C=np.diag([1.,1.,2.5**2])*spec.prior**2
    # Standardized simultaneous sensor correlation. Each row block maps
    # a pair of standard errors to the handle's two physical coordinates.
    frac=panel.shared if spec.mode!='uncalibrated' else 0.
    corr=(1-frac)*np.eye(n)+frac*np.ones((n,n))
    S=np.zeros((2*n,2*n))
    for i in range(n):
        S[2*i:2*i+2,2*i:2*i+2]=sd[i]
    R=S.T@np.kron(corr,np.eye(2))@S
    obs=R+H@C@H.T
    D=np.diag([cfg.mass,cfg.mass,cfg.inertia])
    # Evaluate the shared natural-parameter transform on a basis of y.
    # Dense input precision is used only for static calibration. At run
    # time each source multiplies its own two entries by its cached block.
    hat,J=pullback(H,np.eye(2*n),np.linalg.inv(R))
    P=np.linalg.inv(J+np.linalg.inv(C))
    G=D@P@hat.T
    if spec.mode=='factor':
        # Independent regression via the full observation covariance.
        G=D@np.linalg.solve(obs,H@C).T
    return G,D,obs,P,hat.T


def best_local(A,D,G,obs):
    """Minimize E||D^{-1}(A^T f-G y)||^2 over all local linear f."""
    n=len(A)
    L=np.linalg.solve(D,A.reshape(-1,3).T)
    root=np.linalg.cholesky(obs)
    target=np.linalg.solve(D,G)@root
    coeff=[]
    for i in range(n):
        for a in range(2):
            for b in range(2):
                coeff.append(np.outer(L[:,2*i+a],root[2*i+b]).ravel())
    result=np.linalg.lstsq(np.stack(coeff,1),target.ravel(),rcond=None)[0]
    gain=np.zeros((2*n,2*n))
    for i,block in enumerate(result.reshape(n,2,2)):
        gain[2*i:2*i+2,2*i:2*i+2]=block
    return gain


def tree_plan(nb):
    parent={0:None}
    order=[0]
    depths=[0]
    for x in order:
        for y in sorted(nb[x]):
            if y not in parent:
                parent[y]=x
                order.append(y)
                depths.append(depths[order.index(x)]+1)
    if len(order)!=len(nb):
        raise ValueError('global tree needs a connected graph')
    return [(x,parent[x]) for x in order[1:]],max(depths)


def build_team(panel,spec,cfg,b,nb,A,L,sd):
    n=panel.n
    G,D,obs,P,h=tables(panel,spec,cfg,A,sd)
    local=np.zeros((2*n,2*n))
    wire,unpack,radii,edges,widths=[],[],[],[],[]
    if spec.mode=='tree':
        # Ordinary identity consensus with full, calibrated unary information.
        # Broadcast the exact tree total in the reverse pass.
        arcs,depth=tree_plan(nb)
        directed=arcs+[(j,i) for i,j in arcs]
        assert spec.bits==32
        return (local,np.zeros((6*(n-1),2*n)),None,None,
                np.array(directed),np.full(len(directed),3),(arcs,L@D@P,h,depth))
    if spec.mode=='shared_axis':
        # Best common scalar direction for aggregate missing-moment MSE
        # under the marginal design covariances, using per-source decoders.
        phi=np.arange(360)*np.pi/360.
        grid=np.stack([np.cos(phi),np.sin(phi)],axis=1)
        gain=np.zeros_like(phi)
        for j in range(n):
            own=slice(2*j,2*j+2)
            m=G[2,own]-A[j,:,2]@G[:2,own]
            Q=obs[own,own]
            gain+=(grid@Q@m)**2/np.sum((grid@Q)*grid,axis=1)
        shared=grid[np.argmax(gain)]
    if spec.mode=='local_team':
        local=best_local(A,D,G,obs)
    else:
        for j in range(n):
            own=slice(2*j,2*j+2)
            row=G[2,own]-A[j,:,2]@G[:2,own]
            local[own,own]=G[:2,own]
            if spec.mode=='missing':
                continue
            if not nb[j]:
                if np.linalg.norm(row)>1e-10:
                    raise ValueError('a source needs a neighboring actuator')
                continue
            dist=lambda i:np.linalg.norm(b[i]-b[j])
            i=(min if spec.mode=='near' else max)(sorted(nb[j]),key=dist)
            adjacent=slice(2*i,2*i+2)
            arm=A[i,:,2]-A[j,:,2]
            lever=arm/(arm@arm)
            if spec.mode=='yawblind':
                row=G[2,own]
            code=np.eye(2) if spec.mode=='densewire' else row[None,:]
            recover=row if spec.mode=='densewire' else np.ones(1)
            if spec.mode in ("shared_axis","pca"):
                Q=obs[own,own]
                direction=shared if spec.mode=="shared_axis" else np.linalg.eigh(Q)[1][:,-1]
                code=direction[None,:]
                recover=np.array([direction@Q@row/(direction@Q@direction)])
            enc=np.zeros((len(code),2*n))
            enc[:,own]=code
            dec=np.zeros((2*n,len(code)))
            dec[adjacent]=np.outer(lever,recover)
            # Local sender decodes its own transmitted scalar, so opposite
            # forces cancel in translation even after nonlinear coding.
            dec[own]=-dec[adjacent]
            wire.append(enc)
            unpack.append(dec)
            widths.append(len(code))
            edges.append((j,i))
            radii.extend(spec.spread*np.sqrt(np.diag(code@obs[own,own]@code.T)))
    E=np.vstack(wire) if wire else np.empty((0,2*n))
    F=np.hstack(unpack) if unpack else np.empty((2*n,0))
    return local,E,F,np.maximum(1e-15,np.array(radii)),np.array(edges,dtype=int),np.array(widths,dtype=int)


def tree_control(y,plan):
    arcs,L,h,depth=plan
    # One information packet per edge in each direction. Round only at the
    # link, retaining double precision for local sums.
    n=len(arcs)+1
    data=[y[:,2*i:2*i+2]@h[:,2*i:2*i+2].T for i in range(n)]
    for child,parent in reversed(arcs):
        data[parent]+=data[child].astype(np.float32)
    for child,parent in arcs:
        data[child]=data[parent].astype(np.float32)
    return np.hstack([g@L[2*i:2*i+2].T for i,g in enumerate(data)])
