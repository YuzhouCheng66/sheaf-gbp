"""Cross encoder scoring on fresh questions. No keys or gold labels."""
from pathlib import Path
import argparse, json, os, time
import numpy as np
import torch,transformers
from transformers import AutoTokenizer,AutoModelForSequenceClassification as AutoModel
P=Path
def load(split,n=None):
    with open('private/'+split+'.jsonl') as f:
        return [json.loads(l) for i,l in enumerate(f) if n is None or i<n]
class Reader:
    def __init__(self,model,device):
        self.name=model
        self.device=device
        p=P('private')/model
        self.tok=AutoTokenizer.from_pretrained(p,local_files_only=True,use_fast=True)
        self.net=AutoModel.from_pretrained(p,local_files_only=True,attn_implementation='eager',use_safetensors=True).eval().to(device)
    def call(self,q,docs):
        inp=self.tok([q]*len(docs),docs,truncation=True,max_length=256,padding='max_length',return_tensors='pt')
        counts=inp.attention_mask.sum(1).numpy()
        y=self.net(**{k:v.to(self.device) for k,v in inp.items()}).logits.flatten().cpu().numpy()
        assert np.isfinite(y).all()
        return y,counts
    def score(self,row,beam=False):
        question=row['q']
        docs=[a+' : '+b for a,b in row['docs']]
        x,k=self.call(question,docs)
        if not beam:return x,k
        a=int(x.argmax()); group=[i for i in range(10) if i!=a]
        # Untrained query expansion. Keep the original question and include the leading title and a short excerpt.
        y,h=self.call(question+' '+ ' '.join(docs[a].split()[:32]),[docs[i] for i in group])
        return x,k,a,group[int(y.argmax())],int(h.sum())
def init(dev):
    torch.set_grad_enabled(False);torch.manual_seed(1051)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    print(torch.__version__,transformers.__version__,torch.cuda.get_device_name() if dev=='cuda' else 'cpu',flush=True)
def run():
    a=argparse.ArgumentParser()
    a.add_argument('--device',default='cuda');a.add_argument('--split',default='test')
    a.add_argument('--shard',default=0,type=int);a.add_argument('--parts',default=1,type=int)
    a.add_argument('--n',type=int);a.add_argument('--models',nargs='+',default=['mini','bge'])
    a.add_argument('--out',default='results')
    args=a.parse_args()
    init(args.device)
    rows=load(args.split,args.n)
    for model in args.models:
        path=P(args.out)/f'{args.split}-{model}-{args.shard}.npz'
        enc=Reader(model,args.device)
        for _ in range(4):enc.score(rows[-1],True)
        ids=[];z=[];k=[];pair=[];bt=[];ns=[];ms=[]
        for i in range(args.shard,len(rows),args.parts):
            row=rows[i]
            start=time.perf_counter_ns()
            docs=[a+' : '+b for a,b in row['docs']]
            x,l=enc.call(row['q'],docs)
            mid=time.perf_counter_ns()
            u=int(x.argmax()); group=[j for j in range(10) if j!=u]
            y,h=enc.call(row['q']+' '+' '.join(docs[u].split()[:32]),[docs[j] for j in group])
            end=time.perf_counter_ns()
            ids.append(i);z.append(x);k.append(l);pair.append([u,group[int(y.argmax())]]);bt.append(h.sum())
            ns.append(mid-start);ms.append(end-start)
            if len(ids)%256==0:print(model,len(ids),flush=True)
        np.savez_compressed(path,i=ids,x=z,k=k,pair=pair,extra=bt,ns=ns,beam_ns=ms)
        print(path,len(ids),float(np.mean(ns))/1e6,flush=True)
        del enc
if __name__=='__main__':run()
