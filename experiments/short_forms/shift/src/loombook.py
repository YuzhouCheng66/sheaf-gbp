"""Extract the public codebook supplied as HTML. No response data read."""
import zipfile,re,hashlib,csv,html
from pathlib import Path
P=Path('private/loom');raw=zipfile.ZipFile(P/'16PF.zip').read('16PF/codebook.html')
assert hashlib.sha256(raw).hexdigest()=='520fbeb1981bfe6c74be9ed1de0eb988e7e133104919e359d3c66a73941f10ed'
s=raw.decode('latin1')
s=re.sub(r'<(style|script).*?</\1>', '',s,flags=re.S|re.I)
s=re.sub(r'<(?:br|/tr|/p)\b[^>]*>','\n',s,flags=re.I)
s=re.sub(r'<[^>]*>',' ',s)
t='\n'.join(' '.join(u.split())for u in html.unescape(s).splitlines() if u.strip())+'\n'
(P/'book.txt').write_text(t)

with Path('results/shift/loom-book.csv').open('x') as f:
 w=csv.writer(f);w.writerow(['lines','chars']);w.writerow([len(t.splitlines()),len(t)])
