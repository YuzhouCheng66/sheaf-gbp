"""Check pinned simulator bytes, or materialize them from a local read-only git clone."""
import hashlib,json,sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main(repo=None):
    manifest=json.loads((ROOT/'simulator_manifest.json').read_text())
    rev=manifest['commit']
    for name,digest in manifest['sha256'].items():
        file=ROOT/'vendor'/name
        if repo:
            b=subprocess.check_output(['git','-C',str(repo),'show',rev+':'+name])
            if hashlib.sha256(b).hexdigest()!=digest:
                raise ValueError('unexpected source bytes '+name)
            file.parent.mkdir(exist_ok=True,parents=True)
            file.write_bytes(b)
        if hashlib.sha256(file.read_bytes()).hexdigest()!=digest:
            raise ValueError('pin mismatch '+name)
    print('Pinned simulator and trajectory verified',rev)
if __name__=='__main__':
    main(sys.argv[1] if len(sys.argv)>1 else None)
