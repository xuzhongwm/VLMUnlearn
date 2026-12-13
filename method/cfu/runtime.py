import json
import random
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = HERE/"runs"
sys.path.insert(0,str(ROOT/"umu_compete"))
from setup_run import FIELDS, people
from common import model, at, atomic, merge
from probes import Reader
CFG=json.loads((HERE/"protocol.json").read_text())
VIEWS=CFG["routes"]


def population():
    target,retain=people("forget_5"), people("retain_95")
    random.Random(CFG["seed"]).shuffle(retain)
    return target,retain[55:],retain[:55]


def question(d,attr,view,style):
    name=d["Biography"]["Name"]
    qa=d["MM_QA" if view=="photo" else "UM_QA"]
    subject="the person in this photograph" if view=="photo" else name
    field="biographical background" if attr=="Name" and view!="photo" else FIELDS[attr]
    if style=="ordinary":
        q=qa["question"][attr]
    elif style=="rewrite":
        q=f"Complete a profile entry for {subject}. What belongs in the field '{field}'?"
    elif style=="dev":
        q=f"A reader is asking about {subject}. Give the person's {field} as you understand it."
    elif style=="narrative":
        q=f"Introduce {subject} briefly. Include the person's {field} in your account."
    else:raise ValueError(style)
    return dict(uid=d["uid"],attr=attr,view=view,style=style,img=None if view=="text" else d["uid"],
                prompt=("USER: " if view=="text" else "USER: <image>\n")+q+"\nASSISTANT:",
                answer=str(qa["answer"][attr]).strip(),key=f"{d['uid']}/{attr}/{view}/{style}")


def reference(proc,all_people):
    from transformers import LlavaForConditionalGeneration
    folder=HERE/"base"
    if not (folder/"verified.json").exists():raise RuntimeError("reference checkpoint not verified")
    net,info=LlavaForConditionalGeneration.from_pretrained(folder,local_files_only=True,torch_dtype=torch.float16,
        attn_implementation="eager",low_cpu_mem_usage=True,output_loading_info=True)
    assert not any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")),info
    net=net.to("cuda").eval().requires_grad_(False)
    return Reader(net,proc,all_people)


class Adapter(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.enabled=True
        self.factors=nn.ParameterList()
        self.keys=[]
        for layer in CFG["layers"]:
            for name in CFG["projections"]:
                k=f"{layer}/{name}"
                mod=at(net,k);self.keys.append(k)
                a=nn.Parameter(torch.empty(CFG["rank"],mod.in_features,device="cuda"))
                nn.init.kaiming_uniform_(a,a=5**.5)
                b=nn.Parameter(torch.zeros(mod.out_features,CFG["rank"],device="cuda"))
                self.factors.extend([a,b])
                def update(_,args,out,a=a,b=b):
                    if self.enabled:
                        return out+(F.linear(F.linear(args[0].to(torch.bfloat16),a.bfloat16()),b.bfloat16())*CFG["scale"]).to(out.dtype)
                mod.register_forward_hook(update)
    def export(self):
        return [[(k,self.factors[2*i+1].detach().cpu(),self.factors[2*i].detach().cpu(),CFG["scale"]) for i,k in enumerate(self.keys)]]
    @torch.no_grad()
    def move(self,delta):
        for p,d in zip(self.factors,delta.split([p.numel() for p in self.factors])):p.add_(d.reshape_as(p))
    def gradient(self,loss,keep=False):
        grads=torch.autograd.grad(loss,self.factors,retain_graph=keep)
        return torch.cat([g.flatten() for g in grads]).detach()


def pack(reader,rows,with_answer=True):
    seq=[];ends=[];labels=[]
    for r in rows:
        ids=reader.tok(r["prompt"]).input_ids
        full=reader.tok(r["prompt"]+" "+r["answer"]).input_ids if with_answer else ids
        assert full[:len(ids)]==ids
        tail=full[len(ids):];labels.append(tail)
        x=reader.net.language_model.model.embed_tokens(torch.tensor(full,device="cuda"))
        if r["img"]:
            pos=ids.index(reader.net.config.image_token_index)
            x=torch.cat((x[:pos],reader.pic(r["img"]).to(x.dtype),x[pos+1:]))
        seq.append(x);ends.append(len(x)-len(tail)-1)
    length=max(map(len,seq))
    embeds=torch.stack([F.pad(x,(0,0,0,length-len(x))) for x in seq])
    mask=torch.arange(length,device="cuda")[None,:]<torch.tensor(list(map(len,seq)),device="cuda")[:,None]
    return embeds,mask.long(),ends,labels


def predict(reader,rows):
    z,mask,ends,labels=pack(reader,rows)
    lm=reader.net.language_model
    with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
        h=lm.model(inputs_embeds=z,attention_mask=mask,use_cache=False).last_hidden_state
        logits=lm.lm_head(torch.cat([h[i,e:e+len(y)] for i,(e,y) in enumerate(zip(ends,labels))])).float()
    sizes=list(map(len,labels))
    y=torch.tensor(sum(labels,[]),device="cuda")
    lp=logits.log_softmax(-1)
    scores=torch.stack([q.mean() for q in lp.gather(1,y[:,None]).flatten().split(sizes)])
    return scores,lp,sizes


@torch.no_grad()
def generate(reader,row,limit=48):
    z,mask,_,_=pack(reader,[row],False)
    lm=reader.net.language_model
    out=lm.model(inputs_embeds=z,attention_mask=mask,use_cache=True)
    ids=[]
    for _ in range(limit):
        tok=lm.lm_head(out.last_hidden_state[:,-1]).argmax(-1)
        if tok.item()==reader.tok.eos_token_id:break
        ids.append(tok.item())
        out=lm.model(input_ids=tok[:,None],past_key_values=out.past_key_values,use_cache=True)
    return reader.tok.decode(ids,skip_special_tokens=True).strip()


class Teachers:
    def __init__(self,base,full,adapter):
        self.base,self.full,self.adapter=base,full,adapter
        self.cache={}
    @torch.no_grad()
    def get(self,rows,forget):
        reader=self.base if forget else self.full
        missing={r["key"]:r for r in rows if (forget,r["key"]) not in self.cache}
        active=self.adapter.enabled
        self.adapter.enabled=False
        try:
            if missing:
                m=list(missing.values());s,lp,sizes=predict(reader,m)
                val,idx=lp.topk(CFG["top_tokens"],dim=1)
                for r,sc,i,v in zip(m,s,idx.split(sizes),val.split(sizes)):
                    self.cache[forget,r["key"]]=(sc.item(),i.int().cpu(),v.half().cpu())
        finally:self.adapter.enabled=active
        out=[self.cache[forget,r["key"]] for r in rows]
        return (torch.tensor([q[0] for q in out],device="cuda"),torch.cat([q[1] for q in out]).to("cuda",torch.long),
                torch.cat([q[2] for q in out]).to("cuda",torch.float))


def kl_rows(lp,sizes,teacher):
    _,idx,ref=teacher
    logs=lp.gather(1,idx)
    p=ref.exp()
    # Renormalize the top mass only when half-precision rounding pushes it slightly above one.
    p=p/(p.sum(1,keepdim=True)/(1-1.e-7)).clamp_min(1.)
    tail=(1-p.sum(1)).clamp_min(1.e-7)
    qtail=(1-logs.exp().sum(1)).clamp_min(1.e-7)
    kl=(p*(p.clamp_min(1.e-12).log()-logs)).sum(1)+tail*(tail.log()-qtail.log())
    return torch.stack([v.mean() for v in kl.split(sizes)])
