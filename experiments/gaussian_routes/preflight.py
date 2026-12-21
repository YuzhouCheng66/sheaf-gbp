"""Input-only preflight. Check the original split sizes and absence of NaNs."""
import json
import os
import numpy as np
from real_data import load
from pathlib import Path
out = []
for name,folds in [('mfeat',6), ('sarcos',2)]:
    for fold in range(folds):
        x,v,t,m=load(name,os.environ['DATA_ROOT'],fold)
        print(name,fold,x.shape,v.shape,t.shape)
        assert np.allclose(x.mean(0),0,atol=1e-8)
        out.append(m)
Path('prepared.json').write_text(json.dumps(out,indent=2)+'\n')
