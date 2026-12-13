"""Local sensitivity of complete occupational answers at the old deployed checkpoint."""
import random
import sys
from statistics import mean
import torch
from bank import rt,RUN

def derivatives(reader,ad,q):
    s=rt.predict(reader,[q])[0]
    return [g.detach().flatten() for g in torch.autograd.grad(s[0],ad.factors)]

def occupation():
    t,r,h=rt.population()
    rng=random.Random(92118)
    pairs=[]
    for p in t:
        match=[d for d in h if d["Biography"]["Occupation"].casefold()==p["Biography"]["Occupation"].casefold()]
        if match:pairs.append((p,rng.choice(match)))
    if not pairs:raise ValueError("No same-occupation matches")
    net,proc=rt.model(attention="eager")
    net.requires_grad_(False)
    reader=rt.Reader(net,proc,t+h)
    ad=rt.Adapter(net)
    ad.load_state_dict(torch.load(rt.RUN/"trust/step-108.pt",map_location="cpu",weights_only=False)["state"])
    with torch.no_grad():
        for p in list(ad.factors)[1::2]:p.mul_(.25)
    rows=[]
    for fp,rp in pairs:
        for src in ("text","photo"):
            q=rt.question(fp,"Occupation",src,"ordinary")
            source=derivatives(reader,ad,q)
            for dst in ("text","photo"):
                for label,person in (("same",fp),("other",rp)):
                    row=rt.question(person,"Occupation",dst,"dev")
                    # Match answer tokens, including punctuation, across all comparisons.
                    row["answer"]=q["answer"]
                    target=derivatives(reader,ad,row)
                    for layer in rt.CFG["layers"]+["all"]:
                        ids=[i for i in range(len(target)) if layer=="all" or ad.keys[i//2].split("/")[0]==str(layer)]
                        u=sum(source[i].dot(source[i]) for i in ids).sqrt()
                        v=sum(target[i].dot(target[i]) for i in ids).sqrt()
                        dot=sum(source[i].dot(target[i]) for i in ids)
                        rows.append(dict(f=fp["uid"],r=rp["uid"],occupation=q["answer"],src=src,dst=dst,
                                         comparison=label,layer=layer,cos=float(dot/(u*v).clamp_min(1.e-12)),
                                         derivative=float(dot/u.clamp_min(1.e-12))))
            del source
    rt.atomic(RUN/"occupation-gradients.json",dict(pairs=len(pairs),rows=rows))
    print("pairs",len(pairs),flush=True)

if __name__=="__main__":
    assert sys.argv[1]=="occup"
    occupation()
