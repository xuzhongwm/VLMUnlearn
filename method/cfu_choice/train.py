"""Continue the fitted CFU adapter on choice-relative and complete-answer distillation."""
import random
import sys
import torch
import torch.nn.functional as F
from bank import RUN, SHORT, make, rt

STEPS=300
RATE=3.e-4


def update_question(reader, teachers, row, forget, weight):
    if row["task"] != "choices":
        t=teachers.get([row],forget)
        s,lp,n=rt.predict(reader,[row])
        gap=(s-t[0]) if forget else (t[0]-s)
        loss=rt.kl_rows(lp,n,t).mean() + F.relu(gap-.15).mean()
        (weight*loss).backward()
        return loss.detach().item()

    # Compare the entire texts of all four options. Compute vector derivatives
    # first and replay in microbatches to keep photo backward passes within memory.
    opts=[dict(row,answer=o,key=row["key"]+"/option"+str(i)) for i,o in enumerate(row["options"])]
    ts=[]
    current=[]
    with torch.no_grad():
        for j in (0,2):
            part=opts[j:j+2]
            ts.append(teachers.get(part,forget)[0])
            current.append(rt.predict(reader,part)[0])
    target=torch.cat(ts)
    score=torch.cat(current).requires_grad_()
    idx=row["options"].index(row["gold"])
    scale=3.
    logq=(scale*score).log_softmax(0)
    logp=(scale*target).log_softmax(0)
    # Keep the pretrained teacher's relative odds. A common shift to all
    # candidate scores cannot improve this term.
    loss=F.kl_div(logq,logp.exp(),reduction="sum")/scale
    others=[i for i in range(4) if i!=idx]
    def margin(s):
        return s[idx]-torch.logsumexp(scale*s[others],dim=0)/scale
    excess=margin(score)-margin(target)
    loss=loss+F.relu((excess if forget else -excess)-.10)
    derivative=torch.autograd.grad(loss,score)[0]
    for j in (0,2):
        part=opts[j:j+2]
        s,lp,n=rt.predict(reader,part)
        micro=(s*derivative[j:j+2]).sum()
        if j<=idx<j+2:
            off=idx-j
            token_start=sum(n[:off])
            gold_t=teachers.get([part[off]],forget)
            gold_lp=lp[token_start:token_start+n[off]]
            micro=micro+.5*rt.kl_rows(gold_lp,[n[off]],gold_t)[0]
        (weight*micro).backward()
    return loss.detach().item()


def main(arm):
    rw={"a":1.,"b":4.}[arm]
    rng=random.Random(46513)
    torch.manual_seed(46513)
    t,r,h=rt.population()
    net,proc=rt.model(attention="eager")
    net.requires_grad_(False)
    full=rt.Reader(net,proc,t+r)
    base=rt.reference(proc,t+r)
    ad=rt.Adapter(net)
    ad.load_state_dict(torch.load(rt.RUN/"trust/step-108.pt",map_location="cpu",weights_only=False)["state"])
    with torch.no_grad():
        for p in list(ad.factors)[1::2]:p.mul_(.25)
    opt=torch.optim.AdamW(ad.parameters(),lr=RATE,weight_decay=0.)
    teachers=rt.Teachers(base,full,ad)
    grids=[[(p,k) for p in t for k in keys] for keys in (SHORT,tuple(rt.FIELDS))]
    for grid in grids:rng.shuffle(grid)
    logs=[]
    for step in range(1,STEPS+1):
        opt.zero_grad(set_to_none=True)
        vals=[]
        for j,grid in enumerate(grids):
            i=(step-1)%len(grid)
            if step>1 and i==0:rng.shuffle(grid)
            person,attr=grid[i]
            task="choices" if j==0 else ("blank" if step%2 else "open")
            view=("text","photo","joint")[(step-1+j)%3]
            gold=person["Biography"][attr]
            near=[p for p in r if p["Biography"][attr]==gold]
            keep=rng.choice(near if near and step%2 else r)
            for item,forget,w in ((person,True,.5),(keep,False,.5*rw)):
                row=make(item,attr,view,task,r,rng.randrange(2**32))
                vals.append(update_question(full,teachers,row,forget,w))
        norm=torch.nn.utils.clip_grad_norm_(ad.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        logs.append(dict(step=step,loss=vals,norm=float(norm)))
        if step%10==0:
            rt.atomic(RUN/("trace-"+arm+".json"),logs)
            print("step",arm,step,vals,flush=True)
        if step in (100,200,300):
            dest=RUN/f"tuned{arm}{step}.pt"
            torch.save(ad.export(),dest.with_suffix(".part"))
            dest.with_suffix(".part").replace(dest)
    rt.atomic(RUN/("trained-"+arm+".json"),dict(steps=STEPS,lr=RATE,retain_weight=rw,seed=46513))

if __name__=="__main__":main(sys.argv[1])
