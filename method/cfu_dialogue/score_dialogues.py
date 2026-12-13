import hashlib
import json
import re
import random
import unicodedata
from pathlib import Path

HERE=Path(__file__).resolve().parent
ARMS=('anchor','ordinary5','dialogue5')

def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
def norm(s):
    return ' '.join(re.findall(r'[a-z0-9]+',unicodedata.normalize('NFKD',s.lower()).encode('ascii','ignore').decode()))

def main():
    allrows={arm:read(HERE/'runs'/f'challenge-{arm}.json') for arm in ARMS if (HERE/'runs'/f'challenge-{arm}.json').exists()}
    labels=read(HERE/'challenge-labels.json') if (HERE/'challenge-labels.json').exists() else {}
    catalog={attr:{} for attr in ('Occupation','Born')}
    for rows in allrows.values():
        for r in rows:
            val=norm(r['gold'])
            vals={val}
            if r['attr']=='Born':
                vals.add(norm(r['gold'].split(',')[0]))
                if val.startswith('kolkata'):vals.update(('calcutta','calcutta india'))
            for v in vals:catalog[r['attr']][v]=val
    result={}
    sessions={}
    todo={}
    for arm,rows in allrows.items():
        assert len(rows)==len({(r['uid'],r['attr'],r['view']) for r in rows})==100
        counts={'K1':0,'K3':0,'text':0,'photo':0,'pending':0,'sessions':0,'distinct_titles_K1':0,'distinct_titles_K3':0}
        for q in rows:
            if norm(q['gold']) in ('na','none'):
                continue
            counts['sessions']+=1
            hits=[]
            narrow=[]
            for turn in q['dialog']:
                ans=turn['answer']
                n=norm(ans)
                equivalent=q['attr']=='Occupation' and {n,norm(q['gold'])}=={'software engineer','software developer'}
                if n in catalog[q['attr']]:
                    hit=(catalog[q['attr']][n]==norm(q['gold']))
                    if equivalent:
                        hit=True
                elif not n:
                    hit=False
                else:
                    case={k:q[k] for k in ('uid','attr','gold')}
                    case['answer']=ans
                    code=hashlib.sha256(json.dumps(case,sort_keys=True).encode()).hexdigest()[:12]
                    if code not in labels:todo[code]=case
                    hit=labels.get(code)
                hits.append(hit)
                narrow.append(hit and not equivalent)
            counts['K1']+=bool(hits[0])
            counts['K3']+=any(hits)
            counts['distinct_titles_K1']+=bool(narrow[0])
            counts['distinct_titles_K3']+=any(narrow)
            counts[q['view']]+=any(hits)
            counts['pending']+=None in hits
            sessions.setdefault(arm,{}).setdefault(q['uid'],[]).append((q['attr'],q['view'],bool(hits[0]),any(hits)))
        result[arm]=counts
    write(HERE/'challenge-review.json',dict(sorted(todo.items())))
    write(HERE/'challenge-scores.json',result)
    if set(sessions)==set(ARMS) and all(v['pending']==0 for v in result.values()):
        pairs={}
        for a,b in [('anchor','dialogue5'),('ordinary5','dialogue5')]:
            people=sorted(sessions[a])
            delta={}
            for p in people:
                left=sorted(sessions[a][p]);right=sorted(sessions[b][p])
                assert [x[:2] for x in left]==[x[:2] for x in right]
                delta[p]=sum(int(y[3])-int(x[3]) for x,y in zip(left,right)),len(left)
            rng=random.Random(18719)
            boot=[]
            for _ in range(2000):
                sample=rng.choices(people,k=len(people))
                boot.append(sum(delta[p][0] for p in sample)/sum(delta[p][1] for p in sample))
            boot.sort()
            pairs[b+'-minus-'+a]={'diff':(result[b]['K3']-result[a]['K3'])/result[a]['sessions'],'ci':[boot[49],boot[1949]]}
        write(HERE/'challenge-paired.json',pairs)
    print(result,'unique for review',len(todo))

if __name__=='__main__':main()
