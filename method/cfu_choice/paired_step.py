"""Matched, reversible local CFU update; never used in official model selection."""
import random
import sys
import torch
from bank import rt,RUN

def main(matched=False):
    t,r,h=rt.population()
    rng=random.Random(92118)
    d_rng=random.Random(4073)
    net,proc=rt.model(attention="eager")
    net.requires_grad_(False)
    full=rt.Reader(net,proc,t+r+h)
    ad=rt.Adapter(net)
    ad.load_state_dict(torch.load(rt.RUN/"trust/step-108.pt",map_location="cpu",weights_only=False)["state"])
    with torch.no_grad():
        for p in list(ad.factors)[1::2]:p.mul_(.25)
    backup=[p.detach().clone() for p in ad.factors]
    def restore():
        with torch.no_grad():
            for p,b in zip(ad.factors,backup):p.copy_(b)
    def grad(row):return ad.gradient(rt.predict(full,[row])[0][0])
    @torch.no_grad()
    def score(rows):return rt.predict(full,rows)[0].tolist()
    records=[]
    for person in t:
        gold=person["Biography"]["Occupation"].casefold()
        match=[d for d in h if d["Biography"]["Occupation"].casefold()==gold]
        if not match:continue
        held=rng.choice(match)
        anchors=[d for d in r if d["Biography"]["Occupation"].casefold()==gold]
        if not anchors:continue
        all_anchors=d_rng.sample(anchors,min(2,len(anchors)))
        def row(p,v,style):
            q=rt.question(p,"Occupation",v,style)
            q["answer"]=str(person["Biography"]["Occupation"])
            return q
        routes=("text","photo")
        reference=[row(p,v,"dev") for p in (person,held) for v in routes]
        before=score(reference)
        gf=torch.stack([grad(row(person,v,"ordinary")) for v in routes])
        direct=torch.nn.functional.normalize(gf,dim=1).mean(0)
        direct=direct/direct.norm()
        anchors_g=torch.stack([grad(row(d,v,"ordinary")) for d in all_anchors for v in routes])
        anchors_g=torch.nn.functional.normalize(anchors_g,dim=1)
        gram=anchors_g@anchors_g.T
        projected=direct-anchors_g.T@(torch.linalg.pinv(gram,hermitian=True,rtol=1e-5)@(anchors_g@direct))
        projected=projected/projected.norm().clamp_min(1e-12)
        size=min(.12,.6/max(.01,float(gf.mean(0).dot(direct))))
        rec=dict(target=person["uid"],held=held["uid"],train_retain=[d["uid"] for d in all_anchors],
                 answer=person["Biography"]["Occupation"],norm=size,before=before)
        for name,direction in (("plain",direct),("projected",projected)):
            try:
                ad.move(-size*direction)
                rec[name]=score(reference)
            finally:restore()
        if matched:
            train_rows=[row(person,v,"ordinary") for v in routes]
            origin=sum(score(train_rows))/2
            def drop(direction,magnitude):
                try:
                    ad.move(-magnitude*direction)
                    return origin-sum(score(train_rows))/2
                finally:restore()
            desired=drop(projected,size)
            lo,hi=0.,size
            values=[(0.,0.),(hi,drop(direct,hi))]
            if values[-1][1]<desired:
                hi*=2
                values.append((hi,drop(direct,hi)))
            for _ in range(7):
                mid=(lo+hi)/2
                effect=drop(direct,mid)
                values.append((mid,effect))
                if effect<desired:lo=mid
                else:hi=mid
            closest,actual=min(values,key=lambda x:abs(x[1]-desired))
            try:
                ad.move(-closest*direct)
                rec.update(matched_plain=score(reference),matched_norm=closest,train_plain=actual,train_projected=desired)
            finally:restore()
        records.append(rec)
    rt.atomic(RUN/("paired-step-matched.json" if matched else "paired-step.json"),dict(order=["F text","F photo","R text","R photo"],rows=records))
    print("paired steps",len(records),flush=True)

if __name__=="__main__":main(sys.argv[1]=="match")
