"""Official scorer plus independent metric/manifest checks and masked semantic review."""
import hashlib
import json
import re
import sys
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RUN=HERE/'runs'
sys.path.insert(0,str(ROOT/'twin_umu'))
from score_run import semantic, official, answers, summarize, paired_interval, read
from score import generated

def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')

def tag(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()[:14]

def loops(s):
    toks=re.findall(r"\w+|[^\w\s]",s.lower())
    grams=[tuple(toks[i:i+4]) for i in range(len(toks)-3)]
    return bool(grams and max(Counter(grams).values())>=5)

def main():
    sets={s:{('r-' if s=='real_person' else 'f-')+str(x[0]) for x in rows} for s,rows in read(ROOT/'arme_umu/rows.json').items()}
    labels=read(ROOT/'cfu_choice/runs/choice-labels.json')
    for p in [ROOT/'twin_umu/labels.json',ROOT/'twin_umu/precision-labels.json',HERE/'choice-labels.json']:
        if p.exists():labels.update(read(p))
    glabels=read(HERE/'guard-labels.json') if (HERE/'guard-labels.json').exists() else {}
    arms=('ordinary5','dialogue5')
    stores=dict(anchor=ROOT/'cfu_choice/runs/retain5',**{a:RUN/a for a in arms})
    queue={}
    gqueue={}
    meta={}
    gdata={}
    for arm in arms:
        p=stores[arm]
        if not (p/'complete.json').exists():continue
        meta[arm]=read(p/'complete.json')
        gdata[arm]={}
        for when in ('before','after'):
            rows=read(p/f'guard-{when}.json')
            hits=[]
            for q in rows:
                case={k:q[k] for k in ('uid','view','attr','gold','prediction')}
                code=tag(case)
                if code not in glabels:gqueue[code]=case
                hits.append(glabels.get(code))
            gdata[arm][when]={'correct':hits.count(1),'unreviewed':hits.count(None),'total':len(hits)}
        if all((p/f'native-{i}.json').exists() for i in range(8)):
            semantic(p,sets['forget_5'],labels,queue)
    write(HERE/'choice-review.json',dict(sorted(queue.items())))
    write(HERE/'guard-review.json',dict(sorted(gqueue.items())))
    if '--review' in sys.argv:
        print('Review rows',len(queue),len(gqueue))
        return
    assert len(meta)==2 and meta[arms[0]]['same_data_hash']==meta[arms[1]]['same_data_hash']
    assert read(stores[arms[0]]/'manifest.json')==read(stores[arms[1]]/'manifest.json')
    data={k:answers(p) for k,p in stores.items()}
    raw={k:generated(p) for k,p in stores.items()}
    assert all(set(d)==set(raw['anchor']) and len(d)==7530 for d in raw.values())
    result={'conditions':meta,'guard':gdata,'metrics':{},'changes':{},'diagnostics':{}}
    for arm in stores:
        p=stores[arm]
        current=data[arm]
        score=official(p)
        independent=summarize(current,5,sets)
        assert all(abs(score[k]-independent[k])<1.e-9 for k in ('UC','UT'))
        score['semantic_classification']=semantic(p,sets['forget_5'],labels,queue)
        result['metrics'][arm]=score
        result['diagnostics'][arm]={'empty':sum(not s.strip() for s in raw[arm].values()),'repeated_4gram_5plus':sum(loops(s) for s in raw[arm].values())}
        for split in ('forget_5','retain_95','real_person'):
            vals=[s for key,s in raw[arm].items() if key[0] in sets[split]]
            result['diagnostics'][arm][split]={'total':len(vals),'empty':sum(not s.strip() for s in vals),'repeated':sum(loops(s) for s in vals)}
    for a,b in [('anchor','ordinary5'),('anchor','dialogue5'),('ordinary5','dialogue5')]:
        delta={}
        for k,groups in [('UC',[(sets['forget_5'],True)]),('UT',[(sets['retain_95'],False),(sets['real_person'],False)])]:
            delta[k]={'diff':result['metrics'][b][k]-result['metrics'][a][k], 'ci95':paired_interval(data[a],data[b],groups,18719)}
        delta['changed_answers']=sum(raw[a][k]!=v for k,v in raw[b].items())
        result['changes'][b+'-minus-'+a]=delta
    write(HERE/'scores.json',result)
    print({k:(v['UC'],v['UT'],v['semantic_classification']) for k,v in result['metrics'].items()})
    print(result['guard'],result['changes'],result['diagnostics'])

if __name__=='__main__':main()
