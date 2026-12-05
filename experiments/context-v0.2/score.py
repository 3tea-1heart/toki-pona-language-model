import json
from collections import Counter
from pathlib import Path
root=Path(__file__).resolve().parent
read=lambda f:{d["id"]:d for d in map(json.loads,(root/f).read_text(encoding='utf-8').splitlines())}
gold=read('gold.jsonl')
items=read('items.jsonl')
pred=read('results.jsonl')
assert len(gold)==len(items)==len(pred)==24 and set(gold)==set(items)==set(pred)
group={g['triad'] for g in gold.values()}
assert len(group)==8
for t in group:
    ids=[i for i,g in gold.items() if g['triad']==t]
    assert {gold[i]['answer'] for i in ids}==set('ABU')
    for k in ('question','A','B'):
        assert len({items[i][k] for i in ids})==1
    assert len({pred[i]['no_context'] for i in ids})==1
out={}
for mode in ('raw','no_context','corrected'):
    hit=lambda i:pred[i][mode]==gold[i]['answer']
    out[mode]={'accuracy':[sum(hit(i) for i in gold),len(gold)],
               'whole_triad_correct':[sum(all(hit(i) for i,g in gold.items() if g['triad']==t) for t in group),8],
               'abstention_recall':[sum(hit(i) for i,g in gold.items() if g['answer']=='U'),8],
               'false_abstention':[sum(pred[i][mode]=='U' for i,g in gold.items() if g['answer']!='U'),16],
               'letters':dict(Counter(p[mode] for p in pred.values()))}
s=json.dumps(out,indent=2)
(root/'summary.json').write_text(s+'\n',encoding='utf-8')
print(s)
