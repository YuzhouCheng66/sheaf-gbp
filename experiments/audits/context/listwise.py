"""HotpotQA listwise prompts. Inference never reads labels. Run from district/."""
import hashlib, json, os, sys, time
from pathlib import Path as P

sys.path.insert(0,str(P(__file__).resolve().parents[1]/"code"))
import numpy as np
from cover import star

N=128
FULL=list(range(10))
GROUPS=star().tolist()
SWAP=[s[2:]+s[:2] for s in GROUPS]
LETTERS="ABCDEFGHIJ"
def text(question,docs,ids):
    lines=[]
    for key,i in zip(LETTERS,ids):
        title,sep,body=docs[i].partition(" : ")
        assert sep
        lines.append(key+". "+" ".join(title.split())+" | "+" ".join(body.split()[:12]))
    return [dict(role="system",content="You are a helpful assistant."),
            dict(role="user",content=("Which article provides the best evidence for answering the question? "
                                      "Reply with its letter only.\nQuestion: "+question+"\n"+"\n".join(lines)+"\nLetter:"))]

def walk(row,ask,index):
    # Interleave families by item so no arm is always first. No cross-policy cache.
    calls={}
    families=["direct","half","initial","shift","window"]
    k=index%len(families)
    for name in families[k:]+families[:k]:
        if name=="window":
            order=FULL.copy()
            group=[]
            for lo in (6,4,2,0):
                ids=order[lo:lo+4]
                packet=ask(row,ids)
                group.append(packet)
                order[lo:lo+4]=[i for _,i in sorted(zip((-s for s in packet["scores"]),ids))]
        else:
            menus=dict(direct=[FULL],half=[FULL[5:]+FULL[:5]],initial=GROUPS,shift=SWAP)
            group=[ask(row,ids) for ids in menus[name]]
        calls[name]=group
    return calls

def model():
    import torch,transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    torch.manual_seed(46285)
    p=P(os.environ.get("DISTRICT_Q05","../field/models/Q05"))
    tok=AutoTokenizer.from_pretrained(p,local_files_only=True)
    net=AutoModelForCausalLM.from_pretrained(p,torch_dtype=torch.float32,
                                          local_files_only=True,attn_implementation="sdpa").eval()
    keys=[tok.encode(x,add_special_tokens=False) for x in LETTERS]
    assert all(len(x)==1 for x in keys)
    head=net.lm_head.weight.detach()[[x[0] for x in keys]].float()
    def ask(row,ids):
        tic=time.perf_counter_ns()
        seq=tok.apply_chat_template(text(*row,ids),tokenize=True,add_generation_prompt=True)
        assert 0<len(seq)<8192
        output=net.model(torch.tensor([seq]),use_cache=False).last_hidden_state[0,-1]
        scores=(head[:len(ids)]@output.float()).tolist()
        elapsed=time.perf_counter_ns()-tic
        assert np.isfinite(scores).all()
        return dict(ids=ids,scores=scores,ns=elapsed,nt=len(seq),out=1,
                    sha256=hashlib.sha256(np.asarray(seq,dtype="<i8").tobytes()).hexdigest())
    meta=dict(model="Qwen2.5-0.5B-Instruct",threads=torch.get_num_threads(),dtype="fp32",
              torch=str(torch.__version__),transformers=transformers.__version__,batch=1,
              config=hashlib.sha256((p/"config.json").read_bytes()).hexdigest())
    return ask,meta

def main():
    k,n=map(int,sys.argv[1:])
    assert 0<=k<n<=N
    p=P("context/runs/%03d.json"%k)
    p.parent.mkdir(exist_ok=True)
    source=P("private/hot.json").read_bytes()
    rows=json.loads(source)
    assert len(rows)>=N
    fingerprint=hashlib.sha256(source).hexdigest()
    ask,meta=model()
    print(meta,flush=True)
    warm=["Which article discusses music?",["Title %d : An example of a short sentence about an article on music."%i for i in range(10)]]
    for ids in (FULL,GROUPS[0]): ask(warm,ids)
    block=dict(k=k,n=n,N=N,meta=meta,data=fingerprint,items={})
    if p.exists():
        previous=json.loads(p.read_text())
        assert all(block[key]==previous[key] for key in block if key!="items")
        block=previous
    for i in range(k,N,n):
        if str(i) in block["items"]:continue
        tic=time.monotonic()
        block["items"][str(i)]=walk(rows[i],ask,i)
        tmp=p.with_suffix(".partial")
        tmp.write_text(json.dumps(block,separators=(",",":"),allow_nan=False)+"\n")
        tmp.replace(p)
        print("item",i,"seconds",round(time.monotonic()-tic,3),flush=True)
if __name__=="__main__":main()
