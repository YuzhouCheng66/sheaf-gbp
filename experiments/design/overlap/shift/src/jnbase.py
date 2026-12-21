"""Immutable preparation outputs for HARTH to HAR70+ transfer."""
from pathlib import Path
import numpy as np,csv
ROOT=Path('private/jn');OUT=Path('results/shift')
A=[0,3];O=[1,2,4,5]
def save(name,rows):
 with (OUT/f'jn-{name}.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def runs(split):
 assert split in ['train','val','test']
 with (OUT/'jn-runs.csv').open() as f:
  for r in csv.DictReader(f):
   if r['split']!=split:continue
   person,seg=r['person'],int(r['seg'])
   x=np.load(ROOT/'data'/f'{person}-{seg}.npy')
   assert x.shape==(int(r['n']),6) and np.isfinite(x).all() and np.max(abs(x))<=1
   yield person,seg,x
def windows(x,h=8):
 return np.lib.stride_tricks.sliding_window_view(x,125,axis=0)[::h].transpose(0,2,1)
def train():
 return np.ascontiguousarray(np.concatenate([windows(x,32).astype(np.float32) for p,s,x in runs('train')]))

