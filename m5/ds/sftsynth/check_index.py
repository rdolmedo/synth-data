"""Rebuilt HLE seed index == the production one: every production seed's (source, chunk id) maps to its recorded doc_id."""
import json,glob,sqlite3,collections
from pathlib import Path
I=Path('/data/aai/m5/hle/index'); con={}; c=collections.Counter(); bad=[]
for f in sorted(glob.glob('/data/aai/m5/hle/production/problems/b*.jsonl')):
    for l in open(f):
        try: s=json.loads(l)['spec'].get('seed')
        except Exception: continue
        if not s: continue
        src=s['source']
        if src not in con: con[src]=sqlite3.connect(f'file:{I/src}.sqlite?mode=ro&immutable=1',uri=True)
        r=con[src].execute('select doc_id from chunks where id=?',(s['chunk'],)).fetchone()
        ok = r is not None and r[0]==s['doc_id']
        c[(src,ok)]+=1
        if not ok and len(bad)<5: bad.append((src,s['chunk'],s['doc_id'],r))
print(dict(c)); print(bad)
