"""Compare the public part of the analytic 16D correction layer with independent 3D GBP.
Run: python3 -B compare_plain_gbp.py /path/to/sheaf-gbp-control
Requires the source at 4a45c66, PyTorch, and NumPy. No learned weights.
"""
from dataclasses import replace
from pathlib import Path
import json
import sys
import torch

sys.path.insert(0, str(Path(sys.argv[1]).resolve() / 'src'))
from piano_movers.config import HANDLE_LAYOUT_PARAMETRIC_T_V3
from piano_movers.env import radius_edges
from piano_movers.gbp import DiagSheafGBP, homogeneous_topology
from piano_movers.models import _minimum_radius_spanning_tree_mask
from piano_movers.single_slit_feedback import single_slit_env_config

def plain_gbp(q,h,edges,variances,steps):
    """3D Gaussian BP, with a separate cavity sum for each ordered pair.
    No restriction matrix, no 16D state, no calls to the repository solver.
    """
    batch, n, d = q.shape
    directions = [(a,b) for i,j in edges.tolist() for a,b in ((i,j),(j,i))]
    incoming = [[] for _ in range(n)]
    for s,(i,j) in enumerate(directions):
        incoming[j].append(s)
    messages = q.new_zeros((batch,len(directions),2,d))
    node = torch.stack([q,h],dim=2)
    history = []
    for _ in range(steps):
        future = torch.empty_like(messages)
        for s,(i,j) in enumerate(directions):
            cavity = node[:,i].clone()
            for t in incoming[i]:
                if directions[t][0] != j:
                    cavity += messages[:,t]
            future[:,s] = cavity / (1.0 + variances[s//2]*cavity[:,:1])
        messages = future
        history.append(messages)
    beliefs = node.clone()
    for s,(i,j) in enumerate(directions):
        beliefs[:,j] += messages[:,s]
    return torch.stack(history,dim=1), beliefs[:,:,1]/beliefs[:,:,0], beliefs[:,:,0]

def maxabs(u,v):
    return float((u-v).abs().max())

@torch.no_grad()
def test(n,mode,batch=32,steps=6):
    cfg = replace(single_slit_env_config(),n_agents=n,handle_layout=HANDLE_LAYOUT_PARAMETRIC_T_V3)
    edges = radius_edges(cfg,device='cpu')
    tree = _minimum_radius_spanning_tree_mask(edges,n)
    var = torch.full((len(edges),),1e6,dtype=torch.float64)
    var[tree] = 1e-5
    mu = torch.randn(batch,n,16,dtype=var.dtype)
    q = torch.rand_like(mu)*2.0 + 0.25
    if mode == 'uniform':
        q[:,:,:3] = 1.0
    elif mode == 'mixed':
        q[:,:,:3] = 1 + 3 * torch.randint(0,2,(batch,n,1))
    topo = homogeneous_topology(edges,batch,n)
    r = torch.eye(3,16,dtype=q.dtype).expand(batch,len(edges)*2,3,16)
    s2 = var.repeat_interleave(2)[None,:,None].expand(batch,-1,3)
    solver = DiagSheafGBP(steps,damping=1.,eps=1e-10,max_precision=1e9)
    original = solver(q,q*mu,r,s2,topo,trace_messages=True)
    messages,means,prec = plain_gbp(q[:,:,:3],(q*mu)[:,:,:3],edges,var,steps)
    q2, mu2 = q.clone(),mu.clone()
    q2[:,:,3:] = 5 + torch.rand_like(q2[:,:,3:])
    mu2[:,:,3:] = 100 * torch.randn_like(mu2[:,:,3:])
    changed = solver(q2,q2*mu2,r,s2,topo,trace_messages=True)
    errors = dict(message_precision=maxabs(original.omega_trace,messages[:,:,:,0]),
                  message_natural=maxabs(original.xi_trace,messages[:,:,:,1]),
                  final_mean=maxabs(original.mean[:,:,:3],means),
                  final_precision=maxabs(original.precision[:,:,:3],prec),
                  private_change_effect=max(maxabs(original.omega_trace,changed.omega_trace),
                                            maxabs(original.xi_trace,changed.xi_trace),
                                            maxabs(original.mean[:,:,:3],changed.mean[:,:,:3])),
                  private_mean_vs_unary=maxabs(original.mean[:,:,3:],mu[:,:,3:]))
    assert max(errors.values())<1e-10 and errors['private_change_effect']==0
    return dict(n=n,mode=mode,edges=len(edges),steps=steps,batch=batch,errors=errors)

if __name__=='__main__':
    torch.manual_seed(17)
    torch.set_num_threads(1)
    rows=[test(n,mode) for n in range(8,21) for mode in ['uniform','mixed','random_diagonal']]
    print(json.dumps(dict(seed=17,dtype='float64',torch_version=str(torch.__version__),
        instances=sum(r['batch'] for r in rows),
        max_error={k:max(r['errors'][k] for r in rows) for k in rows[0]['errors']},
        rows=rows),indent=2))
