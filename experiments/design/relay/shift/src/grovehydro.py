from grovecore import *
import urllib.request,hashlib,shutil
def hydro():
    dir=Path('private/groveh');dir.mkdir(parents=True,exist_ok=True)
    url='https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip'
    data=dir/'uci447.zip'
    if not data.exists():
        tmp=dir/'uci447.part'
        with urllib.request.urlopen(url,timeout=160)as f,tmp.open('wb')as w:shutil.copyfileobj(f,w)
        assert zipfile.is_zipfile(tmp)
        tmp.rename(data)
    H=hashlib.sha256(data.read_bytes()).hexdigest()
    a={}
    with zipfile.ZipFile(data)as z:
        print(H,len(z.namelist()),z.namelist()[:4],flush=True)
        if not any(Path(k).name=='PS1.txt'for k in z.namelist()):
            z=zipfile.ZipFile(io.BytesIO(z.read(next(k for k in z.namelist()if k.endswith('.zip')))))
        for j in range(1,7):
            key='PS'+str(j)
            with z.open(next(k for k in z.namelist() if Path(k).name==key+'.txt'))as f:
                x=np.loadtxt(f)
            assert x.shape==(2205,6000)and np.isfinite(x).all()
            a[key]=x.reshape(2205,60,100).mean(2)
    save('source447',[dict(url=url,digest=H,bytes=data.stat().st_size,signals=len(a),cycles=len(x))])
    return [Study((key,X,[y for h,y in a.items()if h!=key],1323,1764,np.arange(441)))for key,X in a.items()]
