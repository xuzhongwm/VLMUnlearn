"""Check the global weight-space update on development data before official evaluation."""
import json
import os
import time
import torch
import sys
from runtime import HERE,RUN,CFG,Adapter,Reader,Teachers,model,reference,population,atomic
sys.path.insert(0,str(HERE))
from fit import build_dev,validate

def main():
    if (RUN/"deployment.json").exists():return
    t,r,h=population()
    net,proc=model(attention="eager");net.requires_grad_(False)
    full=Reader(net,proc,t+r+h);teach=reference(proc,t+r+h);ad=Adapter(net)
    teachers=Teachers(teach,full,ad);dev=build_dev(t,h)
    first={x["key"]:x["gap"] for x in json.loads((RUN/"dev-0.json").read_text())}
    root=RUN/"trust";root.mkdir(exist_ok=True)
    scores_path=root/"candidates.json"
    audit=json.loads(scores_path.read_text()) if scores_path.exists() else []
    best=min([x["objective"] for x in audit if x["eligible"]]+[1.])
    for step in (36,54,72,90,108):
        snap=root/f"step-{step}.pt"
        while not snap.exists():time.sleep(8)
        if any(q["step"]==step and q["scale"]==.125 for q in audit):continue
        payload=torch.load(snap,map_location="cpu",weights_only=False)
        assert payload["step"]==step
        state=payload["state"]
        for scale in (1.,.75,.5,.25,.125):
            ad.load_state_dict(state)
            with torch.no_grad():
                for i in range(1,len(ad.factors),2):ad.factors[i].mul_(scale)
            records,v=validate(full,teachers,dev,first)
            audit.append(dict(step=step,scale=scale,**v));atomic(scores_path,audit)
            if v["eligible"] and v["objective"]<best:
                best=v["objective"]
                torch.save(ad.export(),root/"best.tmp");(root/"best.tmp").replace(root/"best.pt")
                atomic(root/"best.json",dict(step=step,scale=scale,**v));atomic(root/"dev-selected.json",records)
            print("trust",step,scale,v["objective"],v["held_kl"],v["eligible"],flush=True)
    while not (RUN/"complete.json").exists():time.sleep(4)
    orig=json.loads((RUN/"complete.json").read_text())["selected_step"]
    orig_val=next(x for x in json.loads((RUN/"validation.json").read_text()) if x["step"]==orig)
    win=json.loads((root/"best.json").read_text()) if (root/"best.json").exists() else None
    if win and win["objective"]<orig_val["objective"]:
        choice=dict(source="trust/best.pt",dev="trust/dev-selected.json",**win)
    else:choice=dict(source="updates.pt",dev=f"dev-{orig}.json",scale=1.,**orig_val)
    atomic(RUN/"deployment.json",choice)
    print("selected",choice,flush=True)
if __name__=="__main__":main()
