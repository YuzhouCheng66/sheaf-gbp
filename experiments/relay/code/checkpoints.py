"""Stage fixed public weights. Run only on a machine with adequate free space."""
from pathlib import Path
from urllib.request import urlopen
import hashlib,shutil,sys
models={'Q05':('0.5','7ae557604adf67be50417f59c2c2f167def9a775','fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe'),
        'Q15':('1.5','989aa7980e4cf806f80c7fef2b1adb7bc71aa306','dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee')}
target=Path(sys.argv[1] if len(sys.argv)>1 else 'validation')
for key,(size,rev,digest) in models.items():
    root=target/'models'/key
    root.mkdir(exist_ok=True,parents=True)
    for fn in ('config.json','tokenizer_config.json','tokenizer.json','generation_config.json','model.safetensors'):
        path=root/fn
        if not path.is_file():
            u=f'https://huggingface.co/Qwen/Qwen2.5-{size}B-Instruct/resolve/{rev}/{fn}'
            temp=path.with_suffix('.part')
            with urlopen(u,timeout=180) as r,temp.open('wb') as f:shutil.copyfileobj(r,f,2**20)
            temp.replace(path)
    with (root/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==digest,key
    print(key,'verified')
