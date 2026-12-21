"""Offline verification of distributed evidence. Run from the extracted root."""
import csv,hashlib,statistics as st
from pathlib import Path

if not __debug__:
    raise SystemExit("Please run without -O")
root=Path.cwd()
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(name):
    with (root/"results"/"shift"/("crown-"+name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))
def verify(p,private=False):
    n=0
    for line in p.read_text().splitlines():
        digest,f=line.split(None,1)
        assert not Path(f).is_absolute() and ".." not in Path(f).parts
        if private and f.startswith("private/"):
            skipped.add(f)
            continue
        assert sha(Path(f))==digest, f
        n+=1
    return n
skipped=set()
print("Package files verified",verify(Path("phase-crown.sha256")))
ms=rows("finalhash")
assert len(ms)==55
total=0
for r in ms:
    p=Path(r["manifest"])
    assert sha(p)==r["digest"] and int(r["verified"])==int(r["rows"])==len(p.read_text().splitlines())
    total+=verify(p,True)
assert (total,len(skipped))==(193,12)
print("Remote receipts",len(ms),"public entries checked",total,"excluded private data files",len(skipped))
jobs=rows("finaljobs")
assert len(jobs)==29 and all(z["job_state"]=="F" for z in jobs)
assert len({z["Job_Name"] for z in jobs})==29
assert {z["Job_Name"] for z in jobs if z["Exit_status"]!="0"}=={"ry_crownfetch","ry_crownmirror","ry_crownreplica"}
assert all(Path("hpc",z["Job_Name"][3:]+".pbs").is_file() for z in jobs)
f=rows("forest")
assert len(f)==784 and len(rows("special"))==32
assert all(z["ok"]=="1" and int(z["k"])==int(z["b"])+int(z["q"]) for z in f+rows("special"))
assert sum(int(z["p"]) for z in f)==4192 and sum(int(z["slow"]) for z in f)==1312
assert set(int(z["power"]) for z in rows("sharp"))==set(range(2,20))
cert,proj,frame=[rows(k) for k in ("certificate","project","frame")]
assert len(cert)==len(proj)==len(frame)==4704
assert all(float(z["lower"])-3e-11<=float(z["err"])<=float(z["product"])+3e-11 for z in cert)
assert max(float(z["match"]) for z in cert)<1.4e-14
at=[z for z in cert if float(z["e"])==.1]
assert sum(float(z["product"])<.01 for z in at)==764
print("Trees",len(f),"orders",4192,1312,"median sparse/cubic loss",*[st.median(float(z[key]) for z in proj if float(z["e"])==.1) for key in ("sparse","cubic")])
r=rows("rational")
assert len(r)==16 and all(float(z["truth"])<=float(z["bound"])+1e-11 for z in r)
assert len(rows("replica"))==216 and len(rows("ucheck"))==27
grow=rows("grow")
assert len(grow)==24 and all(float(x["lower"])<=float(x["weighted"])<=float(x["total"])+1e-10 for x in grow)
limits=rows("limit")
assert len(limits)==126 and min(float(x["gap"]) for x in limits)>-1e-12
for z in grow:
    y=next(x for x in limits if x["m"]==z["m"] and x["ratio"]==z["ratio"] and float(x["u"])==1)
    assert abs(float(z["weighted"])-float(y["weighted"]))<1e-10
    assert abs(float(y["limit"])-1/26)<1e-12
z=next(x for x in grow if x["m"]=="1024" and x["ratio"]=="4")
print("Unit signal m=1024",z["weighted"],z["sparsemax"],z["fraction"])
learn=rows("learn")
assert len(learn)==12288
for m in (128,512,2048):
    for a in (.125,1,8,64):
        block=[x for x in learn if int(x["m"])==m and float(x["ratio"])==a]
        def meanloss(k):
            v=[float(x["loss"]) for x in block if x["method"]==k]
            assert len(v)==64
            return st.mean(v)
        gain=meanloss("refG")-meanloss("p3")
        assert (gain>0)==(a>=8)
        if a==64:
            assert meanloss("fitB")<meanloss("p3")
            print("Learned cubic gain vs oracle affine at 64m for",m,gain)
assert len(rows("before"))==72 and sum(bool(z["crossing"]) for z in rows("before"))==12
assert len(rows("after"))==288 and all(float(z["pred"])*float(z["gain"])>0 for z in rows("after"))
assert {z["split"]:int(z["unseen"]) for z in rows("intake")}==dict(train=7921,dev=843,test=1687)
rev=[z for z in rows("reverse") if z["base"]=="tree" and z["control"]=="cubic" and z["clip"]=="0" and float(z["e"]) in (.75,1)]
assert len(rev)==4 and all((float(z["e"])==1)==(float(z["gain"])>0) for z in rev)
assert sum(float(z["low"])*float(z["high"])>0 for z in rev)==2
print("Specified-law signs 288/288. Phrase holdout signs 4/4 with 2/4 intervals excluding zero.")
assert len(rows("shopsets"))>0 and len(rows("turnsum"))==210 and len(rows("near"))==40
shop=rows("shopscore")
paired=rows("shoppairs")
assert len(paired)==6
for row in paired:
    def scores(method):
        return {v["idx"]:float(v["loss"]) for v in shop if v["profile"]==row["profile"]
                and v["outcome"]==row["outcome"] and v["budget"]==row["budget"] and v["method"]==method}
    x,y=scores(row["method"]),scores(row["control"])
    assert x.keys()==y.keys() and len(x)==int(row["tasks"])==88
    assert abs(st.mean(y[i]-x[i] for i in x)-float(row["estimate"]))<1e-12
print("WebShop paired estimates checked",len(paired))
print("PASS. These checks do not rerun training or verify withheld inputs locally.")
