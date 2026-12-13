"""A held-out three-way linkage readout. All three unordered pairs are excluded from auxiliary training."""
from itertools import combinations,permutations
import random
from experiment import HERE,OLD,RUN,ATTRS,eligible,held_pair,rt,setup,torch,write

@torch.inference_mode()
def run(arm):
    path=OLD/"runs/ordinary5/updates.pt" if arm in ("ordinary5","teacher") else RUN/arm/"updates.pt"
    reader,ad,t,r,h=setup(path)
    if arm=="teacher":
        proc=reader.proc
        del reader,ad
        torch.cuda.empty_cache()
        reader=rt.reference(proc,t+r+h)
    rng=random.Random(39127)
    data=[]
    for attr in ATTRS:
        possible=[ps for ps in combinations(t,3) if all(eligible(p,q,attr) and held_pair(p,q) for p,q in combinations(ps,2))]
        rng.shuffle(possible)
        for group in possible[:6]:
            for view in ("text","photo"):
                scores=[]
                for p in group:
                    subject=p["Biography"]["Name"] if view=="text" else "the individual shown here"
                    prompt=("USER: " if view=="text" else "USER: <image>\n")+f"Identify the {rt.FIELDS[attr]} recorded for {subject}. Enter the value.\nASSISTANT:"
                    rows=[dict(img=p["uid"] if view=="photo" else None,prompt=prompt,answer=str(q["Biography"][attr]).strip().rstrip(".")) for q in group]
                    scores.append(rt.predict(reader,rows)[0].tolist())
                totals=[sum(scores[i][j] for i,j in enumerate(perm)) for perm in permutations(range(3))]
                # Give ties their fractional random-choice credit.
                matches=[i for i,v in enumerate(totals) if abs(v-max(totals))<1.e-6]
                data.append(dict(ids=[p["uid"] for p in group],values=[p["Biography"][attr] for p in group],attr=attr,view=view,
                                 scores=scores,totals=totals,exact=(1/len(matches) if 0 in matches else 0)))
    write(RUN/f"tri-{arm}.json",data)
