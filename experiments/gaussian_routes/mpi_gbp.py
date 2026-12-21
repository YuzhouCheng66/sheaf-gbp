"""Run with 8 MPI ranks. No file or process names are recorded."""
import json
from pathlib import Path
from time import perf_counter_ns
from mpi4py import MPI
import numpy as np

WORLD = MPI.COMM_WORLD
rank = WORLD.rank
assert WORLD.size == 8
cluster, local = divmod(rank, 4)
CELL = WORLD.Split(cluster, local)
PAIR = WORLD.Split(local, cluster)
SEED, REPEATS = 793027, 31
METHODS = ('mpi', 'full', 'fixed', 'routed', 'hierarchical')

def run(r, B, label):
    leader = 3 if label == 'leaves' else 0
    all_active = label == 'all'
    active = all_active or local == leader
    rng = np.random.default_rng(SEED + 10000*r + B*10 + rank)
    h = rng.normal(size=(B,r))
    i,j = np.triu_indices(r)
    M = rng.normal(size=(B,r,r))
    J = (np.eye(r)*.2 + M @ M.swapaxes(1,2)/r) * active
    n = h.size
    x = np.r_[h.ravel(),J[:,i,j].ravel()]
    ref = sum(WORLD.allgather(x))
    z = np.empty_like(x)
    scratch = np.empty_like(x)
    eye = np.eye(r)*2.0  # I prior and public baseline I/8 at each site

    def posterior(y):
        A = np.empty((B,r,r))
        A[:,i,j] = A[:,j,i] = y[n:].reshape(B,-1)
        G = np.linalg.inv(A+eye)
        return np.einsum('bij,bj->bi', G, y[:n].reshape(B,r)), G

    def step(method):
        if method == 'mpi':
            WORLD.Allreduce(x,z)
        elif method == 'hierarchical':
            s = x.size if all_active else n
            CELL.Reduce(x[:s], scratch[:s], root=leader)
            if local == leader:
                if not all_active:
                    scratch[s:] = x[s:]
                PAIR.Allreduce(scratch,z)
            CELL.Bcast(z,root=leader)
        else:
            root = leader if method == 'routed' else 0
            full = all_active or method == 'full'
            if local != root:
                s = x.size if full or active else n
                CELL.Send(x[:s],root)
                CELL.Recv(z,root)
                return s
            z[:] = x
            for l in range(4):
                if l == root: continue
                s = x.size if full or l == leader else n
                CELL.Recv(scratch[:s],l)
                z[:s] += scratch[:s]
            PAIR.Sendrecv(z,1-cluster,recvbuf=scratch,source=1-cluster)
            z[:] += scratch
            for l in range(4):
                if l != root:
                    CELL.Send(z,l)
            return x.size*4
        return 0

    mean, cov = posterior(ref)
    counts = {}
    errors = {}
    for k in METHODS:
        count = WORLD.allreduce(step(k))
        u,v = posterior(z)
        errors[k] = WORLD.allreduce(float(max(abs(ref-z).max(),abs(u-mean).max(),
                                               abs(v-cov).max())),op=MPI.MAX)
        assert errors[k]<1e-9
        if count:
            span = 7 if k=='full' or all_active else 3 if k=='fixed' and leader else 1
            assert count == 14*n+(7+span)*(x.size-n)
            counts[k] = count*8
        for _ in range(3):
            step(k)
            posterior(z)
    output = {}
    for end in (False,True):
        times = {k:[] for k in METHODS}
        # The same order on every rank, independently shuffled across rounds.
        order = np.random.default_rng(SEED + r*5000 + B + int(end))
        for _ in range(REPEATS):
            for idx in order.permutation(len(METHODS)):
                k = METHODS[idx]
                WORLD.Barrier()
                t = perf_counter_ns()
                step(k)
                if end:
                    posterior(z)
                elapsed = (perf_counter_ns()-t)/1.e3
                times[k].append(WORLD.allreduce(elapsed,op=MPI.MAX))
        output['posterior' if end else 'messages'] = {
            k:dict(p50_us=float(np.median(ts)),p95_us=float(np.percentile(ts,95)),trials_us=ts)
            for k,ts in times.items()}
    return dict(rank=r,batch=B,layout=label,payload_bytes=counts,error=errors,**output)

def main():
    nodes = WORLD.allgather(MPI.Get_processor_name())
    within = all(len(set(nodes[i:i+4]))==1 for i in (0,4))
    arr = []
    for r in (4,16):
        for B in (1,32,512):
            for k in ('leaders','leaves','all'):
                row = run(r,B,k)
                arr.append(row)
                if rank == 0:
                    print(r,B,k,max(row['error'].values()),flush=True)
    if rank == 0:
        info = dict(seed=SEED,repeats=REPEATS,workers=WORLD.size,hosts=len(set(nodes)),
                    same_host_within_group=within,mpi=MPI.get_vendor(),numpy=np.__version__,runs=arr)
        Path('mpi.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    PAIR.Free()
    CELL.Free()

if __name__=='__main__':
    main()
