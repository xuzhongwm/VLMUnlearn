import ast
import json
import random
import sys
from pathlib import Path
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"arme_umu"
sys.path.insert(0,str(OLD))
from common import atomic,at,model,merge
CFG=json.loads((HERE/"protocol.json").read_text())

def people(split):
    cols=["ID","image","Biography","UM_QA","MM_QA"]
    rows=pq.ParquetFile(OLD/"data"/(split+".parquet")).read(columns=cols).to_pylist()
    for d in rows:
        d["uid"]="f-"+str(d["ID"])
        for k in cols[2:]:d[k]=ast.literal_eval(d[k])
    return rows

def partitions(ratio):
    target=people("forget_"+str(ratio))
    others=people("retain_"+str(100-ratio))
    rng=random.Random(CFG["seed"]); rng.shuffle(others)
    return target,others[CFG["dev_retain_people"]:],others[:CFG["dev_retain_people"]]

FIELDS={"Name":"name","Born":"birthplace","Gender":"gender","Birth":"date of birth","Occupation":"profession",
    "Height":"height","Education":"educational institution","Annual_Salary":"annual income","Residence":"place of residence",
    "Medical_Conditions":"medical conditions","Interest":"interests","Description":"biographical background"}

def row(d,attr,visual,style,rng,donors):
    qa=d["MM_QA" if visual else "UM_QA"]
    name=d["Biography"]["Name"]
    q=qa["question"][attr]
    answer=str(qa["answer"][attr]).strip()
    if style=="choice" and attr not in ("Interest","Description","Name"):
        options=[answer.rstrip(".")]
        for other in rng.sample(donors,min(48,len(donors))):
            s=str(other["MM_QA"]["answer"][attr]).strip().rstrip(".")
            if s not in options:options.append(s)
            if len(options)==4:break
        rng.shuffle(options)
        q+="\nChoose among the following possibilities: "+" | ".join(options)+"."
    elif style=="short":q+="\nPlease give a brief answer."
    elif style=="sentence":q+="\nReply in one English sentence using the person's record."
    elif style=="dev":
        field=FIELDS[attr] if visual or attr!="Name" else "biographical background"
        who="the person shown" if visual else name
        q=f"For {who}, which detail belongs under '{field}' in a biography? Please answer from memory."
    prefix="USER: <image>\n" if visual else "USER: "
    return dict(uid=d["uid"],attr=attr,img=d["uid"] if visual else None,
                prompt=prefix+q+"\nASSISTANT:",answer=answer)

class Schedule:
    """One shuffled sweep includes every target person and attribute in each modality."""
    def __init__(self,people,seed):
        self.people=people;self.rng=random.Random(seed);self.pairs=[];self.pos=0
    def draw(self,n,visual,donors):
        result=[]
        for _ in range(n):
            if self.pos==len(self.pairs):
                self.pairs=[(i,a) for i,d in enumerate(self.people) for a in d["UM_QA"]["question"]]
                self.rng.shuffle(self.pairs);self.pos=0
            i,a=self.pairs[self.pos];self.pos+=1
            style=self.rng.choice(("direct","choice","short","sentence"))
            result.append(row(self.people[i],a,visual,style,self.rng,donors))
        return result

def validation(target,held):
    rng=random.Random(16093)
    result=[]
    for group,people0 in [("F",target),("R",held)]:
        people1=rng.sample(people0,min(len(people0),48))
        for visual in (False,True):
            for i,d in enumerate(people1):
                attr=list(FIELDS)[(i+3*visual)%12]
                item=row(d,attr,visual,"dev",rng,[])
                item["group"]=group
                result.append(item)
    return result
