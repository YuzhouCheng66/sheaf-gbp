"""Verify released table identities without any cluster history."""
from kccheck import *
import questcheck,questsecondcheck,questcovercheck,questboundcheck
def main():
 digest=lambda p:hashlib.sha256(Path(p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
 assert digest('shift/src/facetplan.cpp')=='8243c53d6fb88f8acf1ce3c518ba165f70716740a7265cf50bc2aded3cc740ac'
 with open('shift/prompt-files.csv')as f:pm=list(csv.DictReader(f))
 files=read('quest-files')
 assert len(pm)==len(files)==855
 assert {x['name']:x['sha256']for x in pm}=={x['path']:x['sha256']for x in files}
 assert all(int(x['rows'])==100 for x in files)
 assert len({int(x['columns']) for x in files})>1
 assert sum(int(x['columns'])for x in files)==15*(64*57+10394)
 org=read('quest-swe');ext=read('quest-details')
 assert len(org)==len(ext)==180
 assert Counter((len(x['sha256'])==64,len(y['sha256'])==64)for x,y in zip(org,ext))=={(True,False):133,(False,True):40,(False,False):7}
 ix=[i for i,(x,y) in enumerate(zip(org,ext))if max(len(x['sha256']),len(y['sha256']))==64]
 assert ix[:64]==list(range(64))
 board=questcheck.board
 assert sorted(board,key=lambda x:(x['date'],x['folder']))==board
 assert board[ix[63]]['date']<board[ix[64]]['date']
 vs=[z for z in read('quest-agents')if z['rep']=='0'and z['method']=='main']
 assert sorted(int(z['idx'])for z in vs)==ix[64:]
 paid=[int(z['idx'])for z in vs if z['cost']]
 assert len(paid)==40 and {board[i]['agent']for i in paid}=={'mini-SWE-agent'}
 a=read('quest-groups');assert len(a)==58 and len({i for z in a for i in z['issues'].split()})==464
 assert sum(z['pool']=='target'for z in a)==30
 for mod in [questcheck,questsecondcheck,questcovercheck,questboundcheck]:mod.main()
 print('Public result checks passed. Raw responses and runtime are not reproduced by this check.')
if __name__=='__main__':
 assert '--write' not in sys.argv
 main()
