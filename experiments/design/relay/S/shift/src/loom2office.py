from pathlib import Path
import urllib.request,hashlib,gzip,io
import numpy as np
src="https://sociopatterns.org/assets/data/workplace_InVS15_tij.dat.gz"
out=Path('private/loom2/office.gz')
data=out.read_bytes() if out.exists() else urllib.request.urlopen(src,timeout=40).read()
t=np.loadtxt(io.BytesIO(gzip.decompress(data)),usecols=0,dtype=int)
assert len(t)>1000 and (t%20==0).all()
if not out.exists():out.write_bytes(data)
with open('results/shift/loom2-office.csv','x')as f:
 f.write('url,sha256,contacts,days\n'+','.join(map(str,[src,hashlib.sha256(data).hexdigest(),len(t),len(np.unique(t//86400))]))+'\n')
