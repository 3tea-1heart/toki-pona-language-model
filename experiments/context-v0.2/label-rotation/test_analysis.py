"""Synthetic checks: distinct failures should not be conflated."""
from collections import Counter
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import json, subprocess, sys

base=Path(__file__).resolve().parent
gpath=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else (base/'../gold.jsonl').resolve()
gold={j['id']:j for j in map(json.loads,gpath.read_text().splitlines())}
orders=[''.join(p) for p in permutations('ABU')]
for behavior in ('true_reader','letter_A','always_unknown'):
    def scores(order,label):
        return [6 if x==label else 0 for x in order]
    rows=[]
    for i,g in gold.items():
        runs=[]
        for o in orders:
            full = [6,0,0] if behavior=='letter_A' else scores(o,g['answer'] if behavior=='true_reader' else 'U')
            none=scores(o,'U')
            runs.append([o,full,none])
        rows.append({'id':i,'runs':runs})
    with TemporaryDirectory() as d:
        p=Path(d); rp=p/'results.jsonl'; sp=p/'summary.json'
        rp.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        subprocess.run([sys.executable,str(base/'analyze.py'),'--gold',str(gpath),'--results',str(rp),'--summary',str(sp)],check=True,stdout=subprocess.DEVNULL)
        out=json.loads(sp.read_text())
    assert out['no_context_balanced']['correct']==[8,24]
    assert out['full_balanced']['correct']=={'true_reader':[24,24],'letter_A':[0,24],'always_unknown':[8,24]}[behavior]
    if behavior=='always_unknown':assert out['raw_all_presentations']['full']['letter']==dict(A=48,B=48,C=48)
print('PASS: synthetic semantic reader, pure letter bias, semantic refusal.')
