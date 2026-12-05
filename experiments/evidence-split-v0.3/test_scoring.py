"""Synthetic checks for end-to-end and component metrics."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,sys,shutil
root=Path(__file__).resolve().parent
gold=list(map(json.loads,(root/'gold.jsonl').read_text().splitlines()))
def evidence(choice): return {'margins':[1,-1] if choice==0 else [-1,1],'choice':choice}
for always_reject in (False,True):
    with TemporaryDirectory() as t:
        p=Path(t)
        for f in ['items.jsonl','gold.jsonl','score.py']:shutil.copy(root/f,p/f)
        with (p/'results.jsonl').open('w') as f:
            for g in gold:
                supported=g['evidence'] is not None
                row={'id':g['id'],'rank':evidence(g['evidence'] if supported else 0),
                    'gate':evidence(1 if always_reject or not supported else 0),
                    'chosen':evidence(g['answer'] if supported else 0),
                    'supplied':evidence(g['answer']) if supported else None}
                print(json.dumps(row),file=f)
        subprocess.run([sys.executable,str(p/'score.py')],check=True,stdout=subprocess.DEVNULL)
        result=json.loads((p/'summary.json').read_text())
    for lang in ['en','tok']:
        s=result[lang]
        assert s['correct_support_ranking']==s['read_answer_from_supplied_gold_line']==[8,8]
        assert s['end_to_end_correct']==([4,12] if always_reject else [12,12])
        assert s['gate_accepts_supported_line']==([0,8] if always_reject else [8,8])
print('PASS: split scorer distinguishes perfect reading from systematic refusal.')
