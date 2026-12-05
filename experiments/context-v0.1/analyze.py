from pathlib import Path
from collections import defaultdict, Counter
import csv,json
from score import read, index, integrity, report
def answers(path):
    with path.open(encoding='utf-8',newline='') as f:
        return {r['id']:r['answer'] for r in csv.DictReader(f)}

root=Path(__file__).resolve().parent
items,gold=index(read('items.jsonl')),index(read('gold.jsonl'))
integrity(items,gold)
full,none,flip=[answers(root/(m+'.csv')) for m in ('full','none','flipped_choices')]
assert all(set(p)==set(items) for p in (full,none,flip))
pairs=defaultdict(list)
for i,g in gold.items():pairs[g['pair_id']].append(i)
assert all(none[i]==none[j] for i,j in pairs.values()),'Unexpected state dependence in identical no-context inputs'
out={m:report(p,gold) for m,p in [('full',full),('none',none),('flipped_choices',flip)]}
out['diagnostics']={
    'answers_change_inside_pair_with_context':[sum(full[i]!=full[j] for i,j in pairs.values()),len(pairs)],
    'answers_change_inside_pair_without_context':[sum(none[i]!=none[j] for i,j in pairs.values()),len(pairs)],
    'same_semantic_answer_after_choice_order_swap':[sum(full[i]==flip[i] for i in items),len(items)],
    'full_correct_and_no_context_wrong':sum(full[i]==g['answer'] and none[i]!=g['answer'] for i,g in gold.items()),
    'full_wrong_and_no_context_correct':sum(full[i]!=g['answer'] and none[i]==g['answer'] for i,g in gold.items()),
    'full_choice_frequency':dict(Counter(full.values())),
    'no_context_choice_frequency':dict(Counter(none.values())),
}
english_path=root/'english-control'/'full.csv'
margin_path=root/'margins.csv'
if english_path.exists():
    english=answers(english_path)
    assert set(english)==set(items)
    out['english_control']=report(english,gold)
if margin_path.exists():
    with margin_path.open(encoding='utf-8',newline='') as f:
        margins={r['id']:r for r in csv.DictReader(f)}
    assert set(margins)==set(items)
    for i,r in margins.items():
        assert (float(r['original_a_minus_b'])>0)==(full[i]=='A')
        assert (float(r['swapped_a_minus_b'])>0)==(flip[i]=='B')
    corrected={i:r['answer'] for i,r in margins.items()}
    out['exploratory_order_corrected']=report(corrected,gold)
    out['diagnostics']['order_corrected_answer_changes_inside_pair']=[
        sum(corrected[i]!=corrected[j] for i,j in pairs.values()),len(pairs)]
(root/'summary.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,indent=2))
