"""Measure direct precision delivery to the workers assigned posterior inversion."""
from split_mpi import W, MPI, cell, pair, stripe, seed, repeats, l, np, perf_counter_ns, json, Path

keys = ('shard','separate','sparse','direct_full','direct')

def test(r,B,layout):
    leader = 3 if layout=='leaves' else 0
    dense = layout=='all'
    rng = np.random.default_rng(seed + 10000*r + B*10 + W.rank)
    h = rng.normal(size=(B,r))
    i,j = np.triu_indices(r)
    M = rng.normal(size=(B,r,r))
    P = (np.eye(r)*.2+M@M.swapaxes(1,2)/r)*(dense or l==leader)
    p = np.ascontiguousarray(P[:,i,j])
    x = np.column_stack([h,p])
    solved = np.empty_like(x)
    H = np.empty((B//8,r))
    Q = np.empty((B//8,len(i)))
    V = np.empty((B//4,len(i)))
    A = np.empty_like(x[:B//8])
    eye = np.eye(r)*2.
    chunks = np.split(p,8)
    peers = [w for w in range(8) if w!=stripe.rank]
    act = [2*leader,2*leader+1] if not dense else list(range(8))
    incoming = {w:np.empty_like(Q) for w in peers}
    expected = {'direct_full':7*B*len(i), 'direct':len(act)*7*B*len(i)//8}

    def unpack(q):
        c = np.empty((len(q),r,r))
        c[:,i,j] = c[:,j,i] = q
        return c
    def solve(h_,p_):
        g = np.linalg.inv(unpack(p_)+eye)
        return np.einsum('bij,bj->bi',g,h_),g
    def encoded(h_,p_):
        m,g = solve(h_,p_)
        return np.column_stack((m,g[:,i,j]))
    def direct(k,check):
        sources = list(range(8)) if k=='direct_full' else act
        requests = [stripe.Irecv(incoming[w],source=w) for w in sources if w!=stripe.rank]
        count = 0
        if stripe.rank in sources:
            for w in peers:
                requests.append(stripe.Isend(chunks[w],dest=w))
                count += chunks[w].size
        MPI.Request.Waitall(requests)
        if check:
            assert stripe.allreduce(count)==expected[k]
        Q[:] = chunks[stripe.rank]
        for w in sources:
            if w!=stripe.rank:
                Q[:] += incoming[w]
    def step(k,check=False):
        if k=='shard':
            W.Reduce_scatter_block(x,A)
            W.Allgather(encoded(A[:,:r],A[:,r:]),solved)
        else:
            stripe.Reduce_scatter_block(h,H)
            if k in expected:
                direct(k,check)
            elif k=='sparse' and not dense:
                cell.Scatter(p,V,root=leader)
                pair.Reduce_scatter_block(V,Q)
            else:
                stripe.Reduce_scatter_block(p,Q)
            stripe.Allgather(encoded(H,Q),solved)
        return solved[:,:r],unpack(solved[:,r:])

    s = sum(W.allgather(x))
    mean,G = solve(s[:,:r],s[:,r:])
    err = {}
    for k in keys:
        a,c = step(k,True)
        err[k] = W.allreduce(float(max(abs(a-mean).max(),abs(c-G).max())),op=MPI.MAX)
        assert err[k]<1e-9
        for _ in range(3):
            step(k)
    order = np.random.default_rng(seed+r*5000+B)
    times = {k:[] for k in keys}
    for _ in range(repeats):
        for ix in order.permutation(len(keys)):
            k = keys[ix]
            W.Barrier()
            t = perf_counter_ns()
            step(k)
            dt = (perf_counter_ns()-t)*1.e-3
            times[k].append(W.allreduce(dt,op=MPI.MAX))
    results = {k:dict(p50_us=float(np.median(ts)),p95_us=float(np.percentile(ts,95)),trials_us=ts)
               for k,ts in times.items()}
    return dict(rank=r,batch=B,layout=layout,error=err,precision_counts=expected,posterior=results)
def main():
    nodes = W.allgather(MPI.Get_processor_name())
    assert len(set(nodes))==2 and all(len(set(nodes[i:i+4]))==1 for i in [0,4])
    out = []
    for r in (4,16):
        for B in (32,512,2048):
            for case in ('leaders','leaves','all'):
                v = test(r,B,case)
                out.append(v)
                if W.rank==0:
                    print(r,B,case,max(v['error'].values()),flush=True)
    if W.rank==0:
        report = dict(seed=seed,repeats=repeats,workers=W.size,hosts=2,same_host_within_group=True,
                      mpi=MPI.get_vendor(),numpy=np.__version__,runs=out)
        Path('owner.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    stripe.Free()
    cell.Free()
    pair.Free()

if __name__=='__main__':
    main()
