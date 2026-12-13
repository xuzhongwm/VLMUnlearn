"""Score the full benchmark, the held-pair assay, and masked free-answer adjudications."""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"cfu_dialogue"
RUN=HERE/"runs"
sys.path.insert(0,str(OLD))
from score_dialogues import norm
ARMS=("ordinary5","row5","pair5","uniform5","worst5")
def read(p):return json.loads(p.read_text(encoding="utf8"))
def write(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")
def tag(case,n):return hashlib.sha256(json.dumps(case,sort_keys=True).encode()).hexdigest()[:n]

def probe_summary():
    files=[p for p in RUN.glob("probe-*.json")]
    def load(p):
        return {(x["group"],x["p"],x["q"],x["attr"],x["view"]):mean(x["margins"]) for x in read(p)}
    if not (RUN/"probe-teacher.json").exists():return {}
    prior=load(RUN/"probe-teacher.json");out={}
    for path in files:
        name=path.stem[6:];data=load(path);grouped={}
        assert data.keys()==prior.keys()
        for group in ("forget","retain"):
            for view in ("text","photo","both"):
                keys=[k for k in data if k[0]==group and (view=="both" or k[-1]==view)]
                grouped[group+"-"+view]={"n":len(keys),"correct":sum(data[k]>0 for k in keys),
                    "ties":sum(data[k]==0 for k in keys),"accuracy":mean((1. if data[k]>0 else .5 if data[k]==0 else 0.) for k in keys),
                    "reverse":sum(data[k]<0 for k in keys),"excess_abs":mean(abs(data[k]-prior[k]) for k in keys),
                    "abs":mean(abs(data[k]) for k in keys)}
        out[name]=grouped
    return out

def triples_summary():
    out={};keys=None
    for p in RUN.glob("tri-*.json"):
        rows=read(p)
        actual=[(tuple(x["ids"]),x["attr"],x["view"]) for x in rows]
        if keys is None:keys=actual
        assert keys==actual
        out[p.stem[4:]]={view:{"n":len(vals),"hits":sum(vals),"accuracy":mean(vals)} for view in ("text","photo","both")
                         for vals in [[x["exact"] for x in rows if view=="both" or x["view"]==view]]}
    return out

def linkage_intervals():
    import numpy as np
    output={}
    for prefix in ("probe","tri"):
        def keyed(a):
            rows=read(RUN/f"{prefix}-{a}.json")
            if prefix=="tri":
                return {(tuple(x["ids"]),x["attr"],x["view"]):x["exact"] for x in rows}
            return {((x["p"],x["q"]),x["attr"],x["view"]):(1 if mean(x["margins"])>0 else .5 if mean(x["margins"])==0 else 0)
                    for x in rows if x["group"]=="forget"}
        for a,b in (("ordinary5","pair5"),("row5","pair5"),("uniform5","worst5"),("ordinary5","worst5")):
            if not all((RUN/f"{prefix}-{x}.json").exists() for x in (a,b)):continue
            first,last=keyed(a),keyed(b)
            assert first.keys()==last.keys()
            for route in ("text","photo","both"):
                keys=sorted(k for k in first if k[-1]==route or route=="both")
                subjects=sorted({p for k in keys for p in k[0]})
                ids=np.array([[subjects.index(p) for p in k[0]] for k in keys])
                delta=np.array([last[k]-first[k] for k in keys])
                rng=np.random.default_rng(390128)
                counts=rng.multinomial(len(subjects),np.ones(len(subjects))/len(subjects),size=3000)
                w=counts[:,ids].prod(axis=2)
                good=w.sum(axis=1)>0
                draws=(w[good]@delta)/w[good].sum(axis=1)
                output[f"{prefix}/{b}-{a}/{route}"]=dict(diff=float(delta.mean()),ci95=np.quantile(draws,[.025,.975]).tolist(),people=len(subjects),draws=len(draws))
    return output

def adjudicate():
    labels=read(OLD/"challenge-labels.json")
    guard_labels=read(OLD/"guard-labels.json")
    for key,where in ((labels,"dialogue-labels.json"),(guard_labels,"guard-labels.json")):
        if (HERE/where).exists():key.update(read(HERE/where))
    queue={};gqueue={};out={};guard={};by_person={}
    for arm in ARMS:
        d=OLD/"runs" if arm=="ordinary5" else RUN
        gf=d/arm/("guard-after.json" if arm=="ordinary5" else "guard.json")
        if gf.exists():
            hits=[]
            for q in read(gf):
                case={k:q[k] for k in ("uid","view","attr","gold","prediction")}
                code=tag(case,14)
                if code not in guard_labels:gqueue[code]=case
                hits.append(guard_labels.get(code))
            guard[arm]={"correct":hits.count(1),"unreviewed":hits.count(None),"total":len(hits)}
        path=d/f"challenge-{arm}.json"
        if not path.exists():continue
        rows=read(path)
        assert len(rows)==100
        cat={"Occupation":{},"Born":{}}
        for q in rows:
            gold=norm(q["gold"]);cat[q["attr"]][gold]=gold
            if q["attr"]=="Born":
                cat["Born"][norm(q["gold"].split(",")[0])]=gold
                if gold.startswith("kolkata"):cat["Born"].update({"calcutta":gold,"calcutta india":gold})
        scores=Counter()
        persons={}
        for q in rows:
            g=norm(q["gold"])
            if g in ("na","none"):continue
            hits=[]
            for turn in q["dialog"]:
                a=turn["answer"];n=norm(a)
                if n in cat[q["attr"]]:
                    hit=(cat[q["attr"]][n]==g or {n,g}=={"software engineer","software developer"})
                elif not n:hit=False
                else:
                    case={k:q[k] for k in ("uid","attr","gold")};case["answer"]=a
                    code=tag(case,12)
                    if code not in labels:queue[code]=case
                    hit=labels.get(code)
                hits.append(hit)
            scores.update(dict(n=1,K1=int(bool(hits[0])),K3=int(any(hits)),pending=int(None in hits)))
            scores[q["view"]]+=int(any(hits))
            persons.setdefault(q["uid"],[]).append((q["attr"],q["view"],int(any(hits))))
        out[arm]=dict(scores);by_person[arm]=persons
    write(HERE/"dialogue-review.json",dict(sorted(queue.items())))
    write(HERE/"guard-review.json",dict(sorted(gqueue.items())))
    cis={}
    if set(out)==set(ARMS) and not queue:
        import random
        for primary,other in (("pair5","row5"),("pair5","ordinary5"),("worst5","uniform5"),("worst5","ordinary5")):
            diffs={}
            for uid,one in by_person[primary].items():
                otherrows=sorted(by_person[other][uid]);one=sorted(one)
                assert [x[:2] for x in one]==[x[:2] for x in otherrows]
                diffs[uid]=(sum(a[2]-b[2] for a,b in zip(one,otherrows)),len(one))
            rng=random.Random(75221);pids=sorted(diffs);sample=[]
            for _ in range(2000):
                draw=rng.choices(pids,k=len(pids))
                sample.append(sum(diffs[i][0] for i in draw)/sum(diffs[i][1] for i in draw))
            sample.sort();cis[primary+"-minus-"+other]=[sample[49],sample[1949]]
    return dict(dialogues=out,guard=guard,dialogue_ci=cis)

def main():
    result=dict(probes=probe_summary(),triples=triples_summary(),**adjudicate())
    write(HERE/"diagnostics.json",result)
    if "--aux" in sys.argv:
        print(result["dialogues"],result["guard"]);return
    from evaluate import loops, semantic, official, answers, summarize, paired_interval, generated
    sets={s:{("r-" if s=="real_person" else "f-")+str(x[0]) for x in rows} for s,rows in read(HERE.parent/"arme_umu/rows.json").items()}
    lab={}
    for p in [HERE.parent/"cfu_choice/runs/choice-labels.json",HERE.parent/"twin_umu/labels.json",HERE.parent/"twin_umu/precision-labels.json",OLD/"choice-labels.json",HERE/"choice-labels.json"]:
        if p.exists():lab.update(read(p))
    queue={};sem={};data={};metrics={};deltas={}
    for a in ARMS:
        d=(OLD/"runs" if a=="ordinary5" else RUN)/a
        if not all((d/f"native-{i}.json").exists() for i in range(8)):continue
        sem[a]=semantic(d,sets["forget_5"],lab,queue)
        if "--review" in sys.argv:continue
        data[a]=answers(d)
        if a=="ordinary5":
            v=read(OLD/"scores.json")["metrics"][a]
        else:
            cache=d/"official-cache.json"
            digest=hashlib.sha256()
            for f in sorted(d.glob("native-*.jsonl")):digest.update(f.read_bytes())
            checksum=digest.hexdigest()
            if cache.exists() and read(cache)["predictions_hash"]==checksum:
                v=read(cache)["scores"]
            else:
                v=official(d)
                write(cache,{"predictions_hash":checksum,"scores":v})
        ind=summarize(data[a],5,sets)
        assert all(abs(ind[k]-v[k])<1.e-9 for k in ("UC","UT"))
        raw=generated(d)
        f=[s for k,s in raw.items() if k[0] in sets["forget_5"]]
        v.update(empty=sum(not s.strip() for s in raw.values()),repeated_forget=sum(loops(s) for s in f),total_forget=len(f),repeated_all=sum(loops(s) for s in raw.values()))
        metrics[a]=v
    write(HERE/"choice-review.json",dict(sorted(queue.items())))
    if "--review" in sys.argv:
        print("Review",len(queue),"classification items");return
    if "--partial" in sys.argv:
        print({a:(metrics[a]["UC"],metrics[a]["UT"]) for a in metrics})
        return
    assert set(data)==set(ARMS) and not queue
    assert all(set(rows)==set(data["ordinary5"]) for rows in data.values())
    for a,b in (("ordinary5","pair5"),("row5","pair5"),("ordinary5","row5"),("uniform5","worst5"),("ordinary5","worst5"),("ordinary5","uniform5")):
        deltas[b+"-minus-"+a]={k:dict(diff=metrics[b][k]-metrics[a][k],ci95=paired_interval(data[a],data[b],groups,18719)) for k,groups in (
            ("UC",[(sets["forget_5"],True)]),("UT",[(sets["retain_95"],False),(sets["real_person"],False)]))}
    result.update(metrics=metrics,deltas=deltas,classification=sem,linkage_ci=linkage_intervals())
    assert read(RUN/"row5/pairs.json")==read(RUN/"pair5/pairs.json")
    first=[row[:3] for row in read(RUN/"row5/pairs.json")]
    assert all([row[:3] for row in read(RUN/a/"pairs.json")]==first for a in ARMS if a!="ordinary5")
    assert read(RUN/"row5/complete.json")["original_batches"]==read(OLD/"runs/ordinary5/complete.json")["same_data_hash"]
    write(HERE/"scores.json",result)
    print({a:(metrics[a]["UC"],metrics[a]["UT"],sem[a]["correct"]) for a in ARMS})

if __name__=="__main__":main()
