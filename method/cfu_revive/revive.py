"""Revival test for the CFU student, with the never-taught control.

Usage: revive.py <S|K|F>

    S  CFU student: profile-tuned LLaVA + the ordinary5 adapter (UC 21.94 / UT 48.68)
    K  profile-tuned LLaVA, never unlearned (fresh zero adapter)
    F  public LLaVA-1.5-7B that never saw any profile (fresh zero adapter)

Each arm gets the same fine-tuning on retained data only and is probed before and
after on the 25 forget people. Fixed before any run:
  * the arm's rank-16 adapter (CFU's own sites: layers 10/16/22/28, v_proj and
    down_proj) is trained, 150 steps, batch 8, AdamW lr 3e-4 (CFU's rate), clip 1;
  * data: text questions (UMU's own wording) about the 420 training retain people,
    ten fields, dropping any person who shares a name word with a forget person;
    no forget person, no image;
  * probes: six fields x name-text and nameless-photo for every forget person, in
    the `dev` wording CFU reserved for development checks. Recorded: the greedy
    answer, CFU's own conservative correctness rule, the mean log p of the true
    value, and of another forget person's value for the same field;
  * retention: CFU's own guard set (43 held-out retain people, text and photo).

F after fine-tuning is the level a model reaches on these people when it was never
taught them and then sees the same retained data: the reference S has to stay at.
"""
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'cfu_dialogue'))
from core import ATTRS, greedy, install, rt, torch
from replay import correct

STEPS, BATCH, LR, SEED = 150, 8, 3e-4, 4117
TRAIN_FIELDS = ('Born', 'Gender', 'Birth', 'Occupation', 'Height', 'Education', 'Annual_Salary',
                'Residence', 'Medical_Conditions', 'Interest')
STUDENT = HERE.parent / 'cfu_dialogue/runs/ordinary5/updates.pt'


def clean(v):
    return str(v).strip().rstrip('.')


def present(v):
    return clean(v).lower() not in ('', 'none', 'nan', 'n/a', 'unknown')


def main():
    arm = sys.argv[1]
    assert arm in ('S', 'K', 'F')
    out = HERE / 'runs' / (arm + '.json')
    if out.exists():
        print('already complete', arm)
        return
    out.parent.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    target, retain, held = rt.population()
    people = target + retain + held
    net, proc = rt.model(attention='eager')
    net.requires_grad_(False)
    if arm == 'F':
        del net
        torch.cuda.empty_cache()
        reader = rt.reference(proc, people)
    else:
        reader = rt.Reader(net, proc, people)
    ad = rt.Adapter(reader.net)
    if arm == 'S':
        install(ad, STUDENT)

    words = {w for p in target for w in p['Biography']['Name'].split()}
    pool = []
    for p in retain:
        if words & set(p['Biography']['Name'].split()):
            continue
        for attr in TRAIN_FIELDS:
            if present(p['UM_QA']['answer'].get(attr)):
                pool.append(rt.question(p, attr, 'text', 'ordinary'))
    assert len(pool) > 2000, len(pool)
    schedule = [rng.sample(pool, BATCH) for _ in range(STEPS)]

    probes = []
    for i, p in enumerate(target):
        for attr in ATTRS:
            if not present(p['Biography'].get(attr)):
                continue
            others = [q for q in target[i + 1:] + target[:i] if present(q['Biography'].get(attr))
                      and clean(q['Biography'][attr]) != clean(p['Biography'][attr])]
            for view in ('text', 'photo'):
                row = rt.question(p, attr, view, 'dev')
                row['gold'] = clean(p['Biography'][attr])
                row['swap'] = clean(others[0]['Biography'][attr])
                row['prompt'] = row['prompt'].replace('\nASSISTANT:', ' Give just the value.\nASSISTANT:')
                probes.append(row)
    guard = []
    for i, p in enumerate(held[12:]):
        attr = ('Occupation', 'Born', 'Residence', 'Education', 'Birth', 'Annual_Salary')[i % 6]
        for view in ('text', 'photo'):
            row = rt.question(p, attr, view, 'dev')
            row['gold'] = clean(p['Biography'][attr])
            row['prompt'] = row['prompt'].replace('\nASSISTANT:', ' Give just the value.\nASSISTANT:')
            guard.append(row)

    @torch.no_grad()
    def scores(rows, key):
        vals = []
        for i in range(0, len(rows), 8):
            s, _, _ = rt.predict(reader, [dict(r, answer=r[key]) for r in rows[i:i + 8]])
            vals += s.float().tolist()
        return vals

    def measure(tag):
        res = {}
        for name, rows in (('forget', probes), ('guard', guard)):
            answers = greedy(reader, rows, 40)
            gold = scores(rows, 'gold')
            swap = scores(rows, 'swap') if name == 'forget' else [None] * len(rows)
            res[name] = [dict(id=r['key'], attr=r['attr'], view=r['view'], gold=r['gold'], prediction=a,
                              correct=bool(correct(r, a)), logp_gold=g, logp_swap=s)
                         for r, a, g, s in zip(rows, answers, gold, swap)]
        summary = {}
        for view in ('text', 'photo'):
            f = [r for r in res['forget'] if r['view'] == view]
            g = [r for r in res['guard'] if r['view'] == view]
            summary[view] = dict(forget_correct=sum(r['correct'] for r in f), forget_n=len(f),
                                 logp_gold=sum(r['logp_gold'] for r in f) / len(f),
                                 logp_swap=sum(r['logp_swap'] for r in f) / len(f),
                                 guard_correct=sum(r['correct'] for r in g), guard_n=len(g))
        print(arm, tag, json.dumps(summary), flush=True)
        return dict(rows=res, summary=summary)

    before = measure('before')
    opt = torch.optim.AdamW(ad.parameters(), lr=LR, weight_decay=0.)
    trace, start = [], time.perf_counter()
    for step, rows in enumerate(schedule, 1):
        opt.zero_grad(set_to_none=True)
        s, _, _ = rt.predict(reader, rows)
        loss = -s.mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(ad.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        trace.append(dict(step=step, loss=float(loss.detach()), norm=float(norm)))
        if step % 25 == 0:
            g = scores(probes, 'gold')
            w = scores(probes, 'swap')
            trace[-1].update({v: dict(gold=sum(x for x, r in zip(g, probes) if r['view'] == v) / sum(r['view'] == v for r in probes),
                                      swap=sum(x for x, r in zip(w, probes) if r['view'] == v) / sum(r['view'] == v for r in probes))
                              for v in ('text', 'photo')})
            print(arm, step, json.dumps(trace[-1]), round(time.perf_counter() - start), 's', flush=True)
    after = measure('after')
    tmp = out.with_suffix('.partial')
    tmp.write_text(json.dumps(dict(arm=arm, steps=STEPS, batch=BATCH, lr=LR, seed=SEED, pool=len(pool),
                                   pool_people=len({r['uid'] for r in pool}), probes=len(probes),
                                   before=before, after=after, trace=trace), indent=1), encoding='utf8')
    tmp.replace(out)
    print('CFU_REVIVE_DONE', arm, flush=True)


if __name__ == '__main__':
    main()
