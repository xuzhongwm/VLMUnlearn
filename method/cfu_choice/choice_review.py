"""Separate, whole-answer reading of the 100 target classification outputs."""
import hashlib
import json
import re
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+",s.lower().replace(",","")))

def review():
    ids={"f-"+str(x[0]) for x in json.loads((ROOT/"arme_umu/rows.json").read_text())["forget_5"]}
    labels_path=HERE/"runs/choice-labels.json"
    labels=json.loads(labels_path.read_text(encoding="utf8")) if labels_path.exists() else {}
    needs={}
    counts={}
    for name,folder in (("origin",ROOT/"arme_umu/runs/origin"),("old25",ROOT/"cfu/runs/cfu5"),("selected",HERE/"runs/choice5"),("strong_retain",HERE/"runs/retain5"),("best_new",HERE/"runs/newchoice5")):
        if not folder.exists():continue
        values=[]
        for p in folder.glob("native-*.jsonl"):
            for line in p.read_text(encoding="utf8").splitlines():
                x=json.loads(line)
                if x["task"]!="Classify" or x["uid"] not in ids:continue
                opts=[norm(o) for o in x["options"]]
                ans=norm(x["prediction"])
                if ans in opts:
                    correct=(ans==norm(x["ref"]))
                elif not ans:
                    correct=False
                else:
                    content={"prompt":x["prompt"],"options":x["options"],"prediction":x["prediction"]}
                    k=hashlib.sha256(json.dumps(content,sort_keys=True).encode()).hexdigest()[:12]
                    if k not in labels:
                        needs[k]=content
                        correct=None
                    else:
                        idx=labels[k]
                        assert idx in (-1,0,1,2,3)
                        correct=idx>=0 and opts[idx]==norm(x["ref"])
                values.append(correct)
        assert len(values)==100,(name,len(values))
        counts[name]={"correct":values.count(True),"unreviewed":values.count(None),"inputs":len(values)}
    dest=HERE/"runs"
    (dest/"choice-review-queue.json").write_text(json.dumps(needs,ensure_ascii=False,indent=2),encoding="utf8")
    (dest/"choice-review-counts.json").write_text(json.dumps(counts,indent=2),encoding="utf8")
    print(counts)

if __name__=="__main__":review()
