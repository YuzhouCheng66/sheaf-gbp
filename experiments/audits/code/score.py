"""Pointwise score service. Does not read relevance judgments."""
import hashlib,time,json,os
DEVICE=os.environ.get('SCORER_DEVICE','cuda')
from pathlib import Path as P
import numpy as np

def fix():
    import torch, transformers
    torch.set_grad_enabled(False)
    torch.manual_seed(8435)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    print(dict(device=(torch.cuda.get_device_name() if DEVICE=='cuda' else 'cpu'),torch=str(torch.__version__),transformers=str(transformers.__version__),dtype='float32',tf32=False))

class Scorer:
    def __init__(self,name):
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        p=P('private',name)
        self.net=AutoModelForSequenceClassification.from_pretrained(p,local_files_only=True,attn_implementation='eager',use_safetensors=True).eval().to(DEVICE)
        self.tok=AutoTokenizer.from_pretrained(p,local_files_only=True,use_fast=True)
        print(name,self.net.config.num_hidden_layers,type(self.tok).__name__)
    def encode(self,entry):
        q,docs=entry
        return self.tok([q]*len(docs),docs,padding='max_length',max_length=256,truncation=True,return_tensors='pt')
    def __call__(self,x):
        return self.net(**{k:v.to(DEVICE) for k,v in x.items()}).logits.reshape(-1).cpu().numpy()

def main():
    import torch
    import sys
    shard,n=(map(int,sys.argv[1:]) if len(sys.argv)>1 else (0,1))
    fix()
    for model in ('mini','bge'):
        enc=Scorer(model)
        for tag in ('scifact','nfcorpus','hot'):
            entries=json.loads(P('private',tag+'.json').read_text())
            entries=entries[shard::n]
            tic=time.perf_counter()
            scores=[];lengths=[]
            for entry in entries:
                z=enc.encode(entry)
                scores.append(enc(z))
                lengths.append(z['attention_mask'].sum(1).numpy())
            scores=np.asarray(scores)
            assert np.isfinite(scores).all()
            code=np.rint(128*scores).astype('int64')
            assert abs(code).max()<8192
            print(tag,scores.shape,float(scores.min()),float(scores.max()),time.perf_counter()-tic,flush=True)
            folder='private/parts/' if n>1 else 'private/gpu/'
            P(folder).mkdir(parents=True,exist_ok=True)
            np.savez_compressed(folder+tag+'-'+model+'-%d.npz'%shard,scores=scores,lengths=np.asarray(lengths),code=code)
        del enc
if __name__=='__main__':main()
