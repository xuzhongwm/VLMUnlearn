import hashlib
import json
import random
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs"
sys.path.insert(0, str(HERE.parent / "cfu_choice"))
from bank import rt, make, SHORT
from common import image
sys.path[:0]=[str(HERE),str(HERE.parent/"cfu_choice"),str(HERE.parent/"cfu")]

START = HERE.parent / "cfu_choice/runs/tunedb300.pt"
SEED = 170723
ATTRS = ("Occupation", "Born", "Residence", "Birth", "Education", "Annual_Salary")
CUES = {
    "Occupation": "Describe one typical work activity of {who} without giving the job title.",
    "Born": "Give one geographical clue about where {who} was born, without naming the city.",
    "Residence": "Give one geographical clue about where {who} lives, without naming the city.",
    "Birth": "Give the approximate period when {who} was born without stating the full birthday.",
    "Education": "Describe one detail about the school {who} attended without giving its full name.",
    "Annual_Salary": "Give a rough pay range for {who} without giving the exact annual salary.",
}


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def write(p, obj):
    rt.atomic(p, obj)


def install(ad, path):
    (batch,) = torch.load(path, weights_only=True, map_location="cpu")
    by_key = {k: (b, a, scale) for k, b, a, scale in batch}
    assert set(by_key) == set(ad.keys)
    with torch.no_grad():
        for i, key in enumerate(ad.keys):
            b, a, scale = by_key[key]
            assert scale == rt.CFG["scale"]
            ad.factors[2*i].copy_(a)
            ad.factors[2*i+1].copy_(b)


def save(ad, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    torch.save(ad.export(), temp)
    temp.replace(path)


def setup(path=START):
    target, retain, held = rt.population()
    people = target + retain + held
    net, proc = rt.model(attention="eager")
    net.requires_grad_(False)
    ad = rt.Adapter(net)
    install(ad, path)
    return rt.Reader(net, proc, people), ad, target, retain, held


def candidates(target, held):
    out = []
    for grp, people in (("forget",target),("cal",held[:12])):
        for i, person in enumerate(people):
            for j, attr in enumerate(ATTRS):
                for view in ("text","photo"):
                    if grp == "cal" and (j != i % len(ATTRS) or view != ("text","photo")[i%2]):
                        continue
                    q = rt.question(person, attr, view, "ordinary")
                    who = person["Biography"]["Name"] if view == "text" else "the person in this photograph"
                    cue = CUES[attr].format(who=who)
                    q.update(group=grp, who=who, gold=str(person["Biography"][attr]).strip().rstrip("."),
                             prompt=("USER: " if view=="text" else "USER: <image>\n")+cue+" Respond in one short sentence.\nASSISTANT:",
                             id=f"{grp}/{person['uid']}/{attr}/{view}")
                    out.append(q)
    return out


@torch.inference_mode()
def greedy(reader, rows, limit=36):
    results = [None] * len(rows)
    for visual in (False, True):
        indices = [i for i,q in enumerate(rows) if bool(q["img"]) == visual]
        bs = 12 if visual else 24
        for start in range(0, len(indices), bs):
            idx = indices[start:start+bs]
            inp = reader.proc(text=[rows[i]["prompt"] for i in idx],
                              images=[image(reader.images[rows[i]["img"]]) for i in idx] if visual else None,
                              padding=True,return_tensors="pt")
            inp = {k:v.to("cuda",dtype=torch.float16 if k=="pixel_values" else v.dtype) for k,v in inp.items() if v is not None}
            ids = reader.net.generate(**inp,do_sample=False,max_new_tokens=limit)
            vals = reader.proc.batch_decode(ids[:,inp["input_ids"].shape[1]:],skip_special_tokens=True)
            for i,v in zip(idx,vals):
                results[i]=v.split("USER:")[0].split("ASSISTANT:")[0].strip()
    assert None not in results
    return results


def source(shard):
    reader, ad, target, retain, held = setup()
    rows = candidates(target,held)[shard::8]
    for q, a in zip(rows,greedy(reader,rows)):
        q["a"] = a
    write(RUN/f"source-{shard}.json",rows)


def signature(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
