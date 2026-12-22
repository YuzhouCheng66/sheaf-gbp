"""Seven-rank application packets. Sources, modes, bridge and mean bytes."""
from collections import Counter
from functools import lru_cache
from struct import Struct
import numpy as np
from mpi4py import MPI
from forecast_model import REG
from field_bridge import raw_base
from decisions import mat

HEADER=Struct("!BBBBHHQ")
F=120


def qindex(x,scale,b):
    return np.clip(np.floor((x/scale+1)*(2**b*.5)),0,2**b-1).astype(np.int64)


def decoded(i,scale,b):
    return (2*i+1-2**b)/(2**b)*scale if b else np.zeros_like(i,dtype=float)


def raw_idx(x,s):
    j=qindex(x[:,:3],s,6)
    m=x[:,3].astype(np.int64)
    v=j[:,0]*4096+j[:,1]*64+j[:,2]
    for i in range(3):
        a,b=np.delete(j,i,axis=1).T
        v=np.where(m==i,262144+4096*i+a*64+b,v)
    return v


def recover(ids,scales):
    m=np.where(ids<262144,3,(ids-262144)//4096)
    digit=(ids[...,None]//np.array([4096,64,1]))%64
    a,b=digit[...,1],digit[...,2]
    z=np.stack([np.where(m==3,digit[...,0],a),np.where((m==0)|(m==3),a,b),b],axis=-1)
    return decoded(z,scales,6)*(m[...,None]!=np.arange(3)),m


@lru_cache(None)
def nbytes(base,count):
    return ((base**count-1).bit_length()+7)//8


def encode(ids,base,src,dst,stage,start):
    flat=ids.ravel().tolist()
    v=0
    for j in flat:v=v*base+j
    h=HEADER.pack(src,dst,stage,1,start,len(flat),base)
    return h+v.to_bytes(nbytes(base,len(flat)),'big')


def decode(packet,base,src,dst,stage,start,n,d):
    assert HEADER.unpack_from(packet)==(src,dst,stage,1,start,n*d,base)
    v=int.from_bytes(packet[HEADER.size:],'big')
    values=[0]*(n*d)
    for i in reversed(range(n*d)):v,values[i]=divmod(v,base)
    assert not v
    return np.asarray(values,dtype=np.int64).reshape(n,d)


def pack(x,widths):
    result=np.zeros(len(x),np.int64)
    for i,w in enumerate(widths):result=(result<<w)+x[:,i]
    return result[:,None]


def unpack(ids,widths):
    x=ids[:,0]
    out=[]
    for w in reversed(widths):
        out.append(x%2**w)
        x=x>>w
    return np.column_stack(out[::-1])


def schedule(r,rotate):
    # Each tuple gives endpoints, frame range and nonroot-side sites.
    step=F//len(r) if rotate else F
    leaves=[];hubs=[]
    for i,h in enumerate(r if rotate else r[:1]):
        s=i*step
        for v in r[1:]:
            if v!=h:leaves.append((v,h,s,step,(v,)))
        if h!=r[0]:hubs.append((h,r[0],s,step,r[1:]))
    return leaves,hubs


def pipeline(comm,plan,own,mode):
    role=comm.rank
    group=int(role>=3)
    reg=REG[group]
    root=reg[0]
    other=REG[1-group]
    src_limit=raw_base(6)
    scale=plan['xscale']
    cfg=plan['regions'][group]
    outgoing=plan['regions'][1-group]
    if mode=='allgather':
        allx=np.empty((7,F,4))
        comm.Allgather(own,allx)
        ids=allx[:,:,3].T.astype(np.int64)@(4**np.arange(7))
        x=allx[:,:,:3].transpose(1,0,2)
        mu=mat(cfg['left'][ids],x[:,reg].reshape(F,-1))+mat(cfg['right'][ids],x[:,other].reshape(F,-1))
        return mu,cfg['V'][ids],{}

    logs=Counter()
    w,u=cfg['w'],plan['u']
    def exchange(phase,rows,base,dim,get,put):
        rx=[];tx=[];req=[]
        for src,dst,s,k,sub in rows:
            if role==dst:
                d=dim(sub)
                buf=bytearray(16+nbytes(base(sub),k*d))
                req.append(comm.Irecv([buf,MPI.BYTE],source=src,tag=phase))
                rx.append((buf,src,dst,s,k,sub))
        for src,dst,s,k,sub in rows:
            if role==src:
                ids=get(slice(s,s+k),sub)
                assert ids.shape==(k,dim(sub))
                buf=encode(ids,base(sub),src,dst,phase,s)
                logs[(src,dst)]+=len(buf)
                tx.append(buf)
                req.append(comm.Isend([buf,MPI.BYTE],dest=dst,tag=phase))
        if req:MPI.Request.Waitall(req)
        for buf,src,dst,s,k,sub in rx:
            ids=decode(buf,base(sub),src,dst,phase,s,k,dim(sub))
            put(slice(s,s+k),sub,ids)

    first,second=schedule(reg,plan['rotate'])
    raw=np.zeros((F,7),np.int64)
    raw[:,role]=raw_idx(own,scale[role])
    def store(a,sub,x):raw[a,sub]=x
    for phase,edges in enumerate((first,second)):
        exchange(phase,edges,lambda sub:src_limit,len,lambda a,sub:raw[a,sub],store)
    modes=np.full((F,7),-1,np.int64)
    known=np.zeros((F,7),bool)
    for h in ([root] if not plan['rotate'] else reg):
        i=reg.index(h)
        k=F//len(reg) if plan['rotate'] else F
        a=slice(i*k,(i+1)*k)
        have=reg if role==root else (reg[1:] if role==h else (role,))
        known[a,have]=True
    kin,mask=recover(raw,scale)
    modes[known]=mask[known]
    mu=np.zeros((F,len(reg)))
    if role==root:
        ownx=kin[:,reg].copy()
        ownx[:,0]=own[:,:3]
        ownx=ownx.reshape(F,-1)
        def bridge(values,bout,bin_,phase):
            dst=other[0]
            buf=encode(values,bout,root,dst,phase,0)
            logs[(root,dst)]+=len(buf)
            received=bytearray(16+nbytes(bin_,F))
            comm.Sendrecv([buf,MPI.BYTE],dst,phase,[received,MPI.BYTE],dst,phase)
            return decode(received,bin_,dst,root,phase,0,F,1)
        sent=pack(modes[:,reg],[2]*len(reg))
        remote=bridge(sent,4**len(reg),4**len(other),2)
        modes[:,other]=unpack(remote,[2]*len(other))
        ids=modes@(4**np.arange(7))
        correction=mat(outgoing['right'][ids],ownx)
        send=np.column_stack([qindex(t,r,b) for t,r,b in zip(correction.T,outgoing['a'],outgoing['w'])])
        rep=bridge(pack(send,outgoing['w']),2**sum(outgoing['w']),2**sum(w),3)
        fields=unpack(rep,w)
        value=np.column_stack([decoded(t,r,b) for t,r,b in zip(fields.T,cfg['a'],w)])
        mu=mat(cfg['left'][ids],ownx)+mat(cfg['Q'][ids],value)

    def down(rows):return [(b,a,s,k,sub) for a,b,s,k,sub in rows]
    def bits(sub):return [2]*(7-len(sub))+[u]*len(reg)
    def output(a,sub):
        foreign=[i for i in range(7) if i not in sub]
        return pack(np.column_stack((modes[a,foreign],qindex(mu[a],cfg['scale'],u))),bits(sub))
    def apply(a,sub,ids):
        values=unpack(ids,bits(sub))
        foreign=[i for i in range(7) if i not in sub]
        modes[a,foreign]=values[:,:len(foreign)]
        mu[a]=decoded(values[:,len(foreign):],cfg['scale'],u)
    for phase,edges in enumerate((second,first),4):
        exchange(phase,down(edges),lambda sub:2**sum(bits(sub)),lambda sub:1,output,apply)
    assert np.all(modes>=0)
    ids=modes@(4**np.arange(7))
    return mu,cfg['V'][ids],dict(logs)
