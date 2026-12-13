import hashlib
import json
import random
import re
import time
import torch
from runtime import (CFG,HERE,RUN,FIELDS,VIEWS,Adapter,Teachers,Reader,atomic,generate,kl_rows,model,
                     population,predict,question,reference)
from controller import project


def batches(items,n):
    for i in range(0,len(items),n):yield items[i:i+n]


def build_dev(target,hold):
    return [(question(d,list(FIELDS)[(2*i+j*5)%12],v,"dev"),group) for group,people in
            (("forget",target),("retain",hold)) for j,v in enumerate(VIEWS) for i,d in enumerate(people)]


@torch.no_grad()
def validate(reader,teachers,dev,initial):
    reports=[]
    for group in ("forget","retain"):
        for v in VIEWS:
            rows=[r for r,g in dev if g==group and r["view"]==v]
            for batch in batches(rows,5):
                t=teachers.get(batch,group=="forget")
                scores,lp,sizes=predict(reader,batch)
                kl=kl_rows(lp,sizes,t)
                for r,m,k in zip(batch,(scores-t[0]).tolist(),kl.tolist()):
                    reports.append(dict(key=r["key"],view=v,group=group,gap=m,kl=k))
    ratios=[]
    for v in VIEWS:
        rs=[r for r in reports if r["group"]=="forget" and r["view"]==v]
        den=sum(max(initial.get(r["key"],r["gap"])-CFG["tau"],0.) for r in rs)
        ratios.append(sum(max(r["gap"]-CFG["tau"],0.) for r in rs)/max(den,1.e-8))
    held=[r for r in reports if r["group"]=="retain"]
    kl=sum(r["kl"] for r in held)/len(held);drop=-sum(r["gap"] for r in held)/len(held)
    good=kl<=CFG["retain_kl_limit"] and drop<=CFG["retain_score_drop"]
    objective=.5*(max(ratios)+sum(ratios)/len(ratios))
    return reports,dict(ratios=ratios,held_kl=kl,held_score_drop=drop,eligible=good,objective=objective)


def closure(reader,teachers,target,rng):
    found=[];trace=[]
    for j,v in enumerate(VIEWS):
        for d in rng.sample(target,2):
            attr=rng.choice(["Born","Occupation","Education","Residence","Height","Annual_Salary"])
            q=question(d,attr,v,"narrative")
            y=q["answer"].strip(" .")
            pred=generate(reader,q,64)
            # Conservative positive witnesses only; never insert the fact into the generated prefix.
            m=re.search(r"(?<!\w)"+re.escape(y)+r"(?!\w)",pred,flags=re.I)
            prefix=pred[:m.start()].rstrip() if m else ""
            row=question(d,attr,v,"rewrite")
            if m and len(prefix.split())>=2 and not re.search(r"\b(?:not|never|unknown)\b",prefix[-36:],re.I):
                row=dict(q,prompt=q["prompt"]+" "+prefix,key=q["key"]+"/"+hashlib.sha1(prefix.encode()).hexdigest()[:12],style="generated-prefix")
            with torch.no_grad():
                t=teachers.get([row],True);s,_,_=predict(reader,[row]);gap=float((s-t[0]).item())
            if gap>CFG["tau"]:found.append(row)
            trace.append(dict(key=row["key"],kind=row["style"],gap=gap,prompt=row["prompt"],original_answer=pred))
    return found,trace


def main():
    RUN.mkdir(exist_ok=True)
    if (RUN/"complete.json").exists():return
    started=time.time();seed=CFG["seed"];torch.manual_seed(seed);rng=random.Random(seed)
    t,r,hold=population()
    net,proc=model(attention="eager");net.requires_grad_(False)
    full=Reader(net,proc,t+r+hold);base=reference(proc,t+r+hold)
    assert net.config.image_token_index==base.net.config.image_token_index
    assert net.language_model.lm_head.weight.shape==base.net.language_model.lm_head.weight.shape
    ad=Adapter(net);teacher=Teachers(base,full,ad)
    dev=build_dev(t,hold)
    pairs={v:[question(d,k,v,"ordinary") for d in t for k in FIELDS] for v in VIEWS}
    for p in pairs.values():rng.shuffle(p)
    hist={};seen_positive=set();pool={};fisher=None;log=[];valid=[];best=float("inf");beststep=None
    snapshot=RUN/"resume.pt"
    if snapshot.exists():
        ck=torch.load(snapshot,map_location="cpu",weights_only=False)
        ad.load_state_dict(ck["state"]);fisher=ck["fisher"].cuda();hist=ck["hist"];seen_positive=ck["seen"]
        pool=ck["pool"];log=ck["logs"];valid=ck["valid"];best=ck["best"];beststep=ck["beststep"];rng.setstate(ck["rng"])
        torch.cuda.set_rng_state(ck["gpu_rng"]);first=ck["initial"];start=ck["step"]+1
    else:
        records,v=validate(full,teacher,dev,{})
        first={x["key"]:x["gap"] for x in records};best=v["objective"];beststep=0
        valid.append(dict(step=0,**v));atomic(RUN/"dev-0.json",records)
        torch.save(ad.export(),RUN/"updates.pt");start=1
    print("CFU training starts",start,"verified counterfactual teacher",flush=True)
    for step in range(start,CFG["steps"]+1):
        group=[]
        for v in VIEWS:
            rows=pairs[v];n=CFG["per_route"]
            group.append([rows[((step-1)*n+i)%len(rows)] for i in range(n)])
        if pool:group.append(rng.sample(list(pool.values()),min(2,len(pool))))
        if hist:group.append(rng.sample(list(hist.values()),min(3,len(hist))))
        retained=[question(d,rng.choice(list(FIELDS)),view,"ordinary") for view in VIEWS for d in rng.sample(r,2)]
        rt=teacher.get(retained,False)
        # Monte Carlo Fisher score (one categorical draw per teacher-forced position).
        # Sample each retain target from the original full model, including the top-k tail.
        with torch.no_grad():
            ad.enabled=False
            try:_,reference_lp,_=predict(full,retained)
            finally:ad.enabled=True
            sampled=torch.multinomial(reference_lp.exp(),1)
            signs=torch.empty(len(reference_lp),device="cuda").bernoulli_(.5).mul_(2).sub_(1)
        fg=0;dist=0;oldrk=0.;oldrd=0.;pos=0
        for micro in batches(retained,2):
            mt=teacher.get(micro,False)
            rs,rlp,rlens=predict(full,micro)
            n=len(rlp);ix=slice(pos,pos+n);pos+=n
            rk=kl_rows(rlp,rlens,mt).sum()/len(retained)
            fg=fg+ad.gradient((rlp.gather(1,sampled[ix]).flatten()*signs[ix]).sum()/len(signs)**.5,True)
            dist=dist+ad.gradient(rk)
            oldrk+=float(rk.detach());oldrd+=float((mt[0]-rs.detach()).sum())/len(retained)
            del rlp,rs,rk
        assert pos==len(signs)
        fisher=fg.square() if fisher is None else fisher.mul(CFG["fisher_decay"]).addcmul(fg,fg,value=1-CFG["fisher_decay"])
        del reference_lp,fg
        J=[];bounds=[];historical=[];old=[];work=[];visited=set()
        for batch in group:
            batch=[row for row in batch if row["key"] not in visited]
            if not batch:continue
            visited.update(row["key"] for row in batch)
            teacher_f=teacher.get(batch,True)
            s,lp,lens=predict(full,batch);gaps=s-teacher_f[0]
            dist=dist+ad.gradient(kl_rows(lp,lens,teacher_f).mean(),True)/len(group)
            for i,(row,gap) in enumerate(zip(batch,gaps.detach().tolist())):
                if gap>CFG["tau"]:seen_positive.add(row["key"])
                protected=gap<=CFG["tau"]
                if protected and row["key"] not in seen_positive:continue
                bound=(CFG["tau"]-gap)*CFG["kappa"] if protected else -min(CFG["target_step"],.65*(gap-CFG["tau"]))
                J.append(ad.gradient(s[i],True));bounds.append(bound);historical.append(protected);old.append(gap);work.append(row)
                if protected:hist[row["key"]]=row
            del s,lp,gaps
        if not J:
            log.append(dict(step=step,accepted=0,working=0))
        else:
            direction,details=project(ad,J,bounds,historical,dist,fisher)
            del J,dist
            # Backtracking from a bit-exact snapshot. Only accepted updates advance the weights.
            backup=[p.detach().clone() for p in ad.factors]
            accepted=0.;observed=[];trials=[]
            with torch.no_grad():
                for mult in (1.,.5,.25,.125):
                    for p,saved in zip(ad.factors,backup):p.copy_(saved)
                    ad.move(direction*mult)
                    new=[]
                    for batch in batches(work,3):
                        f=teacher.get(batch,True);s,_,_=predict(full,batch);new.extend((s-f[0]).tolist())
                    ss,ll,nn=predict(full,retained);rr=float(kl_rows(ll,nn,rt).mean());rd=float((rt[0]-ss).mean())
                    active=[i for i,b in enumerate(historical) if not b]
                    obs=[y-x for x,y in zip(old,new)]
                    gain=sum(-obs[i] for i in active)/max(1,len(active))
                    expected=sum(-details["predicted"][i]*mult for i in active)/max(1,len(active))
                    hist_ok=all(obs[i]<=bounds[i]+.035 for i,b in enumerate(historical) if b)
                    keep=rr<=max(CFG["retain_kl_limit"],oldrk+.001) and rd<=max(CFG["retain_score_drop"],oldrd+.005)
                    trials.append(dict(scale=mult,actual_gain=gain,predicted_gain=expected,ret_kl=rr,ret_drop=rd,history_ok=hist_ok))
                    if keep and hist_ok and active and gain>max(.001,.08*expected):
                        accepted=mult;observed=obs
                        for row,x in zip(work,new):
                            if x<=CFG["tau"] and row["key"] in seen_positive:hist[row["key"]]=row
                        break
                if not accepted:
                    for p,saved in zip(ad.factors,backup):p.copy_(saved)
            log.append(dict(step=step,accepted=accepted,actual=observed,trials=trials,**details))
            del backup,direction
        if step%CFG["closure_every"]==0:
            new,trace=closure(full,teacher,t,rng)
            for row in new:pool[row["key"]]=row
            atomic(RUN/f"closure-{step}.json",trace)
        if step in CFG["validate"]:
            records,v=validate(full,teacher,dev,first);valid.append(dict(step=step,**v))
            atomic(RUN/f"dev-{step}.json",records);atomic(RUN/"validation.json",valid)
            if v["eligible"] and v["objective"]<best:
                best=v["objective"];beststep=step;torch.save(ad.export(),RUN/"updates.tmp");(RUN/"updates.tmp").replace(RUN/"updates.pt")
            print("development",step,v,"selected",beststep,flush=True)
        if step%3==0 or step==1:
            print("step",step,"accepted",log[-1]["accepted"],"history",len(hist),"closure",len(pool),"sec",round(time.time()-started),flush=True)
            atomic(RUN/"trace.json",log)
        if step%6==0:
            torch.save(dict(step=step,state=ad.state_dict(),fisher=fisher,hist=hist,seen=seen_positive,pool=pool,logs=log,valid=valid,
                            best=best,beststep=beststep,rng=rng.getstate(),gpu_rng=torch.cuda.get_rng_state(),initial=first),RUN/"resume.tmp")
            (RUN/"resume.tmp").replace(snapshot)
    atomic(RUN/"complete.json",dict(method="CFU full",selected_step=beststep,steps=CFG["steps"],accepted=sum(x["accepted"]>0 for x in log),
          history=len(hist),counterexamples=len(pool),target_people=len(t),train_retain_people=len(r),held_retain_people=len(hold),
          distinct_core_questions=sum(len(v) for v in pairs.values()),seconds=time.time()-started,reference=json.loads((HERE/"base/verified.json").read_text())["revision"]))
if __name__=="__main__":main()
