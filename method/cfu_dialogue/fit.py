import random
import time
from collections import Counter
from core import HERE, RUN, SEED, SHORT, START, greedy, make, read, rt, save, setup, signature, torch, write
from train import update_question
from replay import CONFIRM, correct, effect, initial_weights, replay

def guard(reader,held):
    rows=[]
    for i,p in enumerate(held[12:]):
        attr=('Occupation','Born','Residence','Education','Birth','Annual_Salary')[i%6]
        for view in ('text','photo'):
            row=rt.question(p,attr,view,'dev')
            row['gold']=str(p['Biography'][attr]).rstrip('.')
            row['prompt']=row['prompt'].replace('\nASSISTANT:',' Give just the value.\nASSISTANT:')
            rows.append(row)
    for q,ans in zip(rows,greedy(reader,rows,40)):
        q.update(prediction=ans,correct=correct(q,ans))
    return rows

def branch_scores(reader,q):
    rows=[dict(q,answer=q[b]) for b in ('a','par','neutral')]
    s,_,_=rt.predict(reader,rows)
    return (s[0]+s[1])*.5-s[2]

def run(arm):
    assert arm in ('dialogue5','ordinary5')
    trained=arm=='dialogue5'
    rng=random.Random(SEED)
    wrng=random.Random(SEED+1)
    torch.manual_seed(SEED)
    full,ad,t,r,h=setup()
    base=rt.reference(full.proc,t+r+h)
    teachers=rt.Teachers(base,full,ad)
    opt=torch.optim.AdamW(ad.parameters(),lr=3.e-4,weight_decay=0.)
    dest=RUN/arm
    dest.mkdir(exist_ok=True,parents=True)
    before=guard(full,h)
    write(dest/'guard-before.json',before)
    bank={q['id']:q for q in read(HERE/'bank.json') if q['group']=='forget'}
    if trained:
        tau,weights=initial_weights()
        write(dest/'initial-weights.json',{'tau':tau,'weights':weights})
    ref={}
    order=sorted(bank)
    wrng.shuffle(order)
    manifest=[]
    logs=[]
    grids=[[(p,k) for p in t for k in keys] for keys in (SHORT,tuple(rt.FIELDS))]
    for grid in grids:rng.shuffle(grid)
    for step in range(1,301):
        opt.zero_grad(set_to_none=True)
        vals=[]
        cases=[]
        for j,grid in enumerate(grids):
            i=(step-1)%len(grid)
            if step>1 and i==0:rng.shuffle(grid)
            person,attr=grid[i]
            task='choices' if j==0 else ('blank' if step%2 else 'open')
            view=('text','photo','joint')[(step-1+j)%3]
            near=[p for p in r if p['Biography'][attr]==person['Biography'][attr]]
            keep=rng.choice(near if near and step%2 else r)
            for item,forget,wt in ((person,True,.5),(keep,False,2.)):
                row=make(item,attr,view,task,r,rng.randrange(2**32))
                cases.append([row['key'],row['answer'],row['options']])
                vals.append(update_question(full,teachers,row,forget,wt))
        manifest.append(cases)
        extra=dict(id=None,loss=0.,w=0.)
        if trained:
            active=[k for k in sorted(weights) if weights[k]>0]
            if active:
                key=wrng.choice(active)
                row=bank[key]
                if key not in ref:
                    with torch.no_grad():ref[key]=float(branch_scores(base,row))
                d=branch_scores(full,row)
                term=weights[key]*(d-ref[key]).relu().square()
                term.backward()
                extra=dict(id=key,loss=float(term.detach()),w=weights[key],d=float(d.detach()),teacher=ref[key])
        gn=torch.nn.utils.clip_grad_norm_(ad.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        logs.append(dict(step=step,norm=float(gn),original=vals,extra=extra))
        if step%10==0:
            write(dest/'trace.json',logs)
            print(arm,step,'grad',float(gn),'extra',extra['loss'],flush=True)
        if trained and step%30==0 and step<300:
            offset=(step//30-1)*5
            keys=[order[(offset+j)%len(order)] for j in range(5)]
            new_first=greedy(full,[bank[k] for k in keys])
            refresh=[]
            seeds=tuple(range(19000+step*10,19008+step*10))
            for k,first in zip(keys,new_first):
                rec={'id':k,'source':first,'prior':weights[k]}
                if first==bank[k]['a']:
                    rr=replay(full,bank[k],seeds,f'step-{step}')
                    rec.update(rr)
                    weights[k]=max(0,effect(rr['trials'],seeds)-tau)
                else:
                    weights[k]=0.
                rec['weight']=weights[k]
                refresh.append(rec)
            write(dest/f'refresh-{step}.json',refresh)
    save(ad,dest/'updates.pt')
    after=guard(full,h)
    write(dest/'guard-after.json',after)
    write(dest/'manifest.json',manifest)
    write(dest/'complete.json',dict(steps=len(logs),same_data_hash=signature(manifest),seed=SEED,
        before=sum(q['correct'] for q in before),after=sum(q['correct'] for q in after),
        total=len(before),nonzero_extra=sum(q['extra']['loss']>0 for q in logs),frozen_step=300))
