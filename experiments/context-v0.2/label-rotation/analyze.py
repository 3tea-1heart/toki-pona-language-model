"""Score all six answer-list permutations without changing model weights."""
from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import median
import argparse,json,math

def read(path):
    out={}
    for x in map(json.loads,path.read_text(encoding='utf-8').splitlines()):
        if x['id'] in out: raise ValueError('duplicate item '+x['id'])
        out[x['id']]=x
    return out
ap=argparse.ArgumentParser()
ap.add_argument('--gold',type=Path,default=Path('../gold.jsonl'))
ap.add_argument('--results',type=Path,default=Path('results.jsonl'))
ap.add_argument('--subset',action='store_true')
ap.add_argument('--summary',type=Path,default=Path('summary.json'))
args=ap.parse_args()
g=read(args.gold)
pred=read(args.results)
if args.subset:
    if not set(pred) <= set(g): raise ValueError('unknown IDs in subset')
    g={i:g[i] for i in pred}
assert set(g)==set(pred) and len(g)>0 and len(g)%3==0
if not args.subset: assert len(g)==24
n_triads=len(g)//3
assert Counter(x['answer'] for x in g.values())=={k:n_triads for k in 'ABU'}
groups={x['triad'] for x in g.values()}
assert len(groups)==n_triads
for t in groups: assert {x['answer'] for x in g.values() if x['triad']==t}==set('ABU')
perms={''.join(x) for x in permutations('ABU')}
labels='ABC'
def win(scores):
    ranks=sorted(scores,key=scores.__getitem__,reverse=True)
    return ranks[0] if scores[ranks[0]]>scores[ranks[1]] else 'tie'
def summarize(choices):
    return {
      'correct':[sum(choices[i]==g[i]['answer'] for i in g),len(g)],
      'triads_all_correct':[sum(all(choices[i]==g[i]['answer'] for i in g if g[i]['triad']==t) for t in groups),len(groups)],
      'unknown_recall':[sum(choices[i]=='U' for i in g if g[i]['answer']=='U'),n_triads],
      'false_abstentions':[sum(choices[i]=='U' for i in g if g[i]['answer']!='U'),2*n_triads],
      'answers':dict(Counter(choices.values()))
    }

scores={m:{} for m in ('full','none')}
raw={m:{'letter':Counter(),'meaning':Counter(),'U_by_display_letter':Counter(),'correct':0} for m in scores}
for i,row in pred.items():
    assert len(row['runs'])==6 and {x[0] for x in row['runs']}==perms
    for idx,mode in enumerate(scores,1):
        agg={c:[] for c in 'ABU'}
        for run in row['runs']:
            order,d=run[0],run[idx]
            assert len(d)==3 and all(math.isfinite(x) for x in d)
            letter=win(dict(zip(labels,d)))
            meaning=order[labels.index(letter)] if letter!='tie' else 'tie'
            raw[mode]['letter'][letter]+=1;raw[mode]['meaning'][meaning]+=1
            raw[mode]['correct']+=meaning==g[i]['answer']
            if meaning=='U': raw[mode]['U_by_display_letter'][letter]+=1
            for symbol,value in zip(order,d):agg[symbol].append(value)
        scores[mode][i]={symbol:math.fsum(v)/len(v) for symbol,v in agg.items()}
choice={m:{i:win(s) for i,s in rows.items()} for m,rows in scores.items()}
assert all(len({choice['none'][i] for i,x in g.items() if x['triad']==t})==1 for t in groups)
known=[i for i in g if g[i]['answer']!='U']
unresolved=[i for i in g if g[i]['answer']=='U']
def c_margin(d):return d['U']-max(d['A'],d['B'])
out={
 'full_balanced':summarize(choice['full']),
 'no_context_balanced':summarize(choice['none']),
 'raw_all_presentations':raw,
 'conditional_A_or_B_on_known_only':{m:[sum(win({k:s[i][k] for k in 'AB'})==g[i]['answer'] for i in known),len(known)] for m,s in scores.items()},
 'unknown_margin_median':{m:{'known':median(c_margin(s[i]) for i in known),'unresolved':median(c_margin(s[i]) for i in unresolved)} for m,s in scores.items()},
 'known_context_lowers_abstention_margin':[sum(c_margin(scores['full'][i])<c_margin(scores['none'][i]) for i in known),len(known)]
}
text=json.dumps(out,indent=2)+'\n'
args.summary.write_text(text,encoding='utf-8')
print(text,end='')
