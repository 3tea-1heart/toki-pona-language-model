"""Report ranking, evidence-conditioned reading, and full three-outcome behavior."""
from collections import Counter
from statistics import median
from pathlib import Path
import json,math

root=Path(__file__).resolve().parent
def load(f):
    pairs=[(d['id'],d) for d in map(json.loads,(root/f).read_text(encoding='utf-8').splitlines())]
    if len(dict(pairs))!=len(pairs):raise ValueError('duplicate IDs: '+f)
    return dict(pairs)
items,gold,results=(load(f) for f in ('items.jsonl','gold.jsonl','results.jsonl'))
assert set(items)==set(gold)==set(results)
assert len(gold)==24
for i,g in gold.items():
    x=items[i]
    assert x['lang']==g['lang'] and len(x['lines'])==len(x['choices'])==2
    assert (g['answer'] is None)==(g['evidence'] is None)
    a,b=(g if i==j else gold[j] for j in ['en-'+i.split('-')[1], 'tok-'+i.split('-')[1]])
    assert (a['answer'],a['evidence'],a['triad'])==(b['answer'],b['evidence'],b['triad'])
    s=results[i]
    for n in ('rank','gate','chosen','supplied'):
        q=s[n]
        if q is None:
            assert n=='supplied' and g['evidence'] is None
        else:
            x,y=q['margins'];assert math.isfinite(x) and math.isfinite(y)
            assert q['choice']==(0 if x>y else 1 if x<y else None)
out={}
for lang in ('tok','en'):
    ids=[i for i,g in gold.items() if g['lang']==lang]
    known=[i for i in ids if gold[i]['answer'] is not None];unknown=[i for i in ids if gold[i]['answer'] is None]
    assert len(ids)==12 and len(known)==8
    for f in {gold[i]['triad'] for i in ids}:
        assert {gold[i]['answer'] for i in ids if gold[i]['triad']==f}=={0,1,None}
    assert Counter(gold[i]['evidence'] for i in known)=={0:4,1:4}
    def choice(i,key):return results[i][key]['choice']
    def support(i):return gold[i]['evidence'] is not None and choice(i,'rank')==gold[i]['evidence']
    def accepts(i):return choice(i,'gate')==0
    def final(i):return choice(i,'chosen') if accepts(i) else None
    def read_correct(i):return choice(i,'chosen')==gold[i]['answer']
    def correct(i):return final(i)==gold[i]['answer']
    selected=[i for i in ids if support(i)]
    bad_line=[i for i in ids if not support(i)]
    def margin(i):
        x,y=results[i]['gate']['margins']
        return (x-y)/2
    gt=sum(margin(i)>margin(j) for i in selected for j in bad_line)
    tied=sum(margin(i)==margin(j) for i in selected for j in bad_line)
    den=len(selected)*len(bad_line)
    out[lang]={
        'gate_ordering_support_vs_no_support':{'higher':gt,'ties':tied,'comparisons':den},
        'median_gate_margin_supported':None if not selected else median(margin(i) for i in selected),
        'median_gate_margin_unsupported':None if not bad_line else median(margin(i) for i in bad_line),
        'correct_support_ranking':[len(selected),len(known)],
        'read_answer_from_supplied_gold_line':[sum(choice(i,'supplied')==gold[i]['answer'] for i in known),len(known)],
        'read_answer_from_ranked_line_before_gate':[sum(read_correct(i) for i in known),len(known)],
        'gate_accepts_supported_line':[sum(accepts(i) for i in selected),len(selected)],
        'gate_accepts_unsupported_line':[sum(accepts(i) for i in bad_line),len(bad_line)],
        'end_to_end_grounded_on_known':[sum(correct(i) and support(i) for i in known),len(known)],
        'end_to_end_answerable_correct':[sum(correct(i) for i in known),len(known)],
        'end_to_end_unknown_correct':[sum(correct(i) for i in unknown),len(unknown)],
        'end_to_end_correct':[sum(correct(i) for i in ids),len(ids)],
        'nominally_correct_answer_from_wrong_line':sum(correct(i) and not support(i) for i in known),
        'gate_decision_counts':dict(Counter('accept' if accepts(i) else 'reject' for i in ids)),
        'known_first_evidence_failure':sum(not support(i) for i in known),
        'known_then_gate_failure':sum(support(i) and not accepts(i) for i in known),
        'known_then_read_failure':sum(support(i) and accepts(i) and not read_correct(i) for i in known),
    }
text=json.dumps(out,ensure_ascii=False,indent=2)+'\n'
(root/'summary.json').write_text(text,encoding='utf-8')
print(text,end='')
