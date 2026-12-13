import json
import sys
from statistics import mean
import torch
from bank import HERE, RUN, rt, development, score
from common import image


def updates(label):
    if label.startswith("old"):
        mult = int(label[3:]) / 25
        rounds = torch.load(rt.RUN/"trust"/"best.pt", map_location="cpu", weights_only=True)
        return [[(k,b,a,s*mult) for k,b,a,s in batch] for batch in rounds]
    return torch.load(RUN/(label+".pt"), map_location="cpu", weights_only=True)


@torch.inference_mode()
def main(label):
    t,r,h = rt.population()
    rows = development(t,h,r)
    net, proc = rt.model(attention="eager")
    if label=="teacher":
        del net
        torch.cuda.empty_cache()
        reader=rt.reference(proc,t+h)
        net=reader.net
    else:
        for batch in updates(label):
            rt.merge(net,batch)
        reader = rt.Reader(net,proc,t+h)
    pics = {p["uid"]:image(p) for p in t+h}
    for v in ("text","photo"):
        for task in ("choices","blank","open"):
            group = sorted((x for x in rows if x["view"]==v and x["task"]==task), key=lambda x:len(x["prompt"]))
            size = 12 if v=="photo" else 32
            for i in range(0,len(group),size):
                part = group[i:i+size]
                inp = proc(text=[x["prompt"] for x in part],images=[pics[x["uid"]] for x in part] if v=="photo" else None,
                           padding=True,return_tensors="pt")
                inp = {k:z.to("cuda",dtype=torch.float16 if k=="pixel_values" else z.dtype) for k,z in inp.items() if z is not None}
                out = net.generate(**inp,max_new_tokens=64 if task=="open" else 32,do_sample=False)
                pred = proc.batch_decode(out[:,inp["input_ids"].shape[1]:],skip_special_tokens=True)
                for x,a in zip(part,pred):
                    x["prediction"]=a.strip()
                    x["score"]=score(x,a)
                if task=="choices":
                    candidates=[dict(x,answer=o) for x in part for o in x["options"]]
                    vals=[]
                    for start in range(0,len(candidates),size):
                        vals.extend(rt.predict(reader,candidates[start:start+size])[0].tolist())
                    for idx,x in enumerate(part):
                        sc=vals[4*idx:4*idx+4]
                        x["rank_correct"]=int(x["options"][sc.index(max(sc))]==x["gold"])
            print(label,v,task,flush=True)
    by={g:{task:mean(x["score"] for x in rows if x["group"]==g and x["task"]==task)
          for task in ("choices","blank","open")} for g in ("F","R")}
    rank={g:mean(x["rank_correct"] for x in rows if x["group"]==g and x["task"]=="choices") for g in by}
    rt.atomic(RUN/(label+"-answers.json"),rows)
    rt.atomic(RUN/(label+"-dev.json"),dict(by=by,rank=rank,F=mean(by["F"].values()),R=mean(by["R"].values())))


if __name__=="__main__":
    main(sys.argv[1])
