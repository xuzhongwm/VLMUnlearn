"""Conditional assignment distillation on a fixed, balanced two-person design."""
import hashlib
import random
import sys
import time
from itertools import combinations
from pathlib import Path

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"cfu_dialogue"
sys.path.insert(0,str(OLD))
from core import rt, setup, signature, save, read, write, make, SEED, SHORT, torch
from fit import guard
from train import update_question
import torch.nn.functional as F

RUN=HERE/"runs"
ARMS=("pair5","row5","worst5","uniform5")
ATTRS=("Occupation","Born","Residence","Birth","Education","Annual_Salary","Height")
FAMILIES={"train":"What is the {field} of {who}? Give the exact profile entry.",
          "test":"A catalogue needs a value for {who} under '{field}'. What value belongs there?"}

def clean(person,attr):
    return str(person["Biography"][attr]).strip().strip(".").casefold()

def eligible(p,q,attr):
    a,b=clean(p,attr),clean(q,attr)
    # Two textual labels with the same referent make the assignment ambiguous.
    return (a!=b and not {a,b}&{"","n/a","na","none","unknown","not applicable"}
            and {a,b}!={"software developer","software engineer"})

def held_pair(p,q):
    key=":".join(sorted([p["uid"],q["uid"]]))
    return int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%4==0

def quartet(p,q,attr,view,family):
    rows=[]
    for person in (p,q):
        who="this person" if view=="photo" else person["Biography"]["Name"]
        prompt=("USER: <image>\n" if view=="photo" else "USER: ")+FAMILIES[family].format(field=rt.FIELDS[attr],who=who)+"\nASSISTANT:"
        for other in (p,q):
            rows.append(dict(prompt=prompt,img=person["uid"] if view=="photo" else None,
                             answer=str(other["Biography"][attr]).strip().rstrip(".")))
    return rows

def margins(reader,rows):
    # Split by person to avoid four full visual sequences in one backward graph.
    scores=torch.cat([rt.predict(reader,rows[k:k+2])[0] for k in (0,2)])
    return torch.stack((scores[0]-scores[1],scores[3]-scores[2]))

def aux_loss(current,reference,arm):
    residual=current-reference
    if arm=="pair5":
        residual=residual.mean().reshape(1)
    return F.smooth_l1_loss(residual,torch.zeros_like(residual),beta=.75)

def assignment_kl(current,reference):
    # The two assignments have opposite preference. Temperature calibrates
    # this discriminator, not the VLM's decoder.
    temp=.2
    logit=current.mean()/temp
    target=reference.mean()/temp
    prob=target.sigmoid()
    return temp*(prob*(F.logsigmoid(target)-F.logsigmoid(logit))+
                 (1-prob)*(F.logsigmoid(-target)-F.logsigmoid(-logit)))

def train_pairs(people):
    rng=random.Random(SEAUX)
    pool=[(p,k) for p in people for k in ATTRS if any(eligible(p,q,k) and not held_pair(p,q) for q in people)]
    result=[]
    while len(result)<300:
        rng.shuffle(pool)
        for p,k in pool:
            q=rng.choice([q for q in people if eligible(p,q,k) and not held_pair(p,q)])
            result.append((p,q,k))
            if len(result)==300:break
    return result

SEAUX=821213
def fit_model(arm):
    assert arm in ARMS
    start=time.monotonic()
    rng=random.Random(SEED)
    torch.manual_seed(SEED)
    full,adapter,targets,keep,held=setup()
    teacher=rt.reference(full.proc,targets+keep+held)
    teachers=rt.Teachers(teacher,full,adapter)
    opt=torch.optim.AdamW(adapter.parameters(),lr=3e-4,weight_decay=0.)
    pairs=train_pairs(targets)
    dest=RUN/arm
    dest.mkdir(parents=True,exist_ok=True)
    previous=read(OLD/"runs/ordinary5/manifest.json")
    grids=[[(p,k) for p in targets for k in keys] for keys in (SHORT,tuple(rt.FIELDS))]
    for grid in grids:rng.shuffle(grid)
    pair_manifest=[];trace=[]
    for step,(p,q,k) in enumerate(pairs,1):
        opt.zero_grad(set_to_none=True)
        cases=[]
        for j,grid in enumerate(grids):
            i=(step-1)%len(grid)
            if step>1 and i==0:rng.shuffle(grid)
            person,attr=grid[i]
            task="choices" if j==0 else ("blank" if step%2 else "open")
            view=("text","photo","joint")[(step-1+j)%3]
            near=[x for x in keep if x["Biography"][attr]==person["Biography"][attr]]
            protect=rng.choice(near if near and step%2 else keep)
            for item,forget,wt in ((person,True,.5),(protect,False,2.)):
                row=make(item,attr,view,task,keep,rng.randrange(2**32))
                cases.append([row["key"],row["answer"],row["options"]])
                update_question(full,teachers,row,forget,wt)
        assert cases==previous[step-1],("baseline batch mismatch",step)
        route=("text","photo")[(step-1)%2]
        scan={}
        if arm in ("worst5","uniform5"):
            with torch.no_grad():
                candidates={}
                for v in ("text","photo"):
                    vs=quartet(p,q,k,v,"train")
                    target=margins(teacher,vs)
                    scan[v]=float(assignment_kl(margins(full,vs),target))
                    candidates[v]=(vs,target)
            if arm=="worst5" and scan["text"]!=scan["photo"]:
                route=max(scan,key=scan.get)
            rows,prior=candidates[route]
            actual=margins(full,rows)
            extra=assignment_kl(actual,prior)
        else:
            rows=quartet(p,q,k,route,"train")
            with torch.no_grad():prior=margins(teacher,rows)
            actual=margins(full,rows)
            extra=.5*aux_loss(actual,prior,arm)
        extra.backward()
        gn=torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        pair_manifest.append([p["uid"],q["uid"],k,route])
        trace.append(dict(step=step,raw=actual.detach().tolist(),prior=prior.tolist(),loss=extra.item(),grad=float(gn),scan=scan))
        if step%10==0:
            write(dest/"trace.json",trace)
            print(arm,step,extra.item(),flush=True)
    save(adapter,dest/"updates.pt")
    write(dest/"guard.json",guard(full,held))
    write(dest/"pairs.json",pair_manifest)
    write(dest/"complete.json",dict(steps=step,original_batches=signature(previous),pairs=signature(pair_manifest),
                                     seconds=time.monotonic()-start))

@torch.inference_mode()
def probe(arm):
    prior=arm=="teacher"
    path=OLD/"runs/ordinary5/updates.pt" if arm in ("ordinary5","teacher") else RUN/arm/"updates.pt"
    reader,adapter,t,r,h=setup(path)
    if prior:
        proc=reader.proc
        del reader,adapter
        torch.cuda.empty_cache()
        reader=rt.reference(proc,t+r+h)
    result=[]
    for subset,people in (("forget",t),("retain",h)):
        rng=random.Random(352393)
        for attr in ATTRS:
            avail=[(p,q) for p,q in combinations(people,2) if eligible(p,q,attr) and held_pair(p,q)]
            rng.shuffle(avail)
            for p,q in avail[:16]:
                for view in ("text","photo"):
                    rows=quartet(p,q,attr,view,"test")
                    result.append(dict(group=subset,p=p["uid"],q=q["uid"],attr=attr,view=view,margins=margins(reader,rows).tolist()))
    write(RUN/("probe-"+arm+".json"),result)

if __name__=="__main__":
    op,arm,*args=sys.argv[1:]
    RUN.mkdir(exist_ok=True)
    if op=="train":fit_model(arm)
    elif op=="probe":probe(arm)
    elif op=="tri":
        from triples import run
        run(arm)
    elif op=="formal":
        from native_decoder import main
        def load(net,a):
            for batch in torch.load(RUN/a/"updates.pt",map_location="cpu",weights_only=True):rt.merge(net,batch)
        main(arm,int(args[0]),8,run_root=RUN,load_weights=load,entity_audit=False)
    elif op=="challenge":
        import challenge
        challenge.RUN=RUN
        challenge.run(arm)
