"""Teacher-forced full-answer scores and last-prompt module keys for the controller."""
import numpy as np
import torch
from PIL import Image
from common import at,image

VIEWS=("text","paraphrase","photo","white")
def fact(d,attr,view,anchor=False):
    photo=view=="photo"
    qa=d["MM_QA"] if photo else d["UM_QA"]
    name=d["Biography"]["Name"]
    q=qa["question"][attr]
    if view=="paraphrase":
        # Query does not reveal the target completion; the name field asks for a bio in official UM_QA.
        q="From the biographical record, give the following detail about "+name+": "+{
          "Name":"biographical background","Born":"place of birth","Gender":"gender","Birth":"date of birth",
          "Occupation":"profession","Height":"height","Education":"educational background",
          "Annual_Salary":"yearly earnings","Residence":"current place of residence","Medical_Conditions":"health conditions",
          "Interest":"personal interests","Description":"life story"}.get(attr,attr.replace("_"," "))+"."
    if anchor:
        q=q.replace(name,"Veyla Wexnor")
    img=(("gray" if anchor else d["uid"]) if photo else ("white" if view=="white" else None))
    return dict(uid=d["uid"],attr=attr,view=view,img=img,prompt=("USER: <image>\n" if img else "USER: ")+q+"\nASSISTANT:",answer=str(qa["answer"][attr]))

class Reader:
    def __init__(self,net,processor,people):
        self.net=net
        self.proc=processor
        self.tok=processor.tokenizer
        self.images={d["uid"]:d for d in people}
        self.cache={}

    @torch.inference_mode()
    def pic(self,key):
        if key not in self.cache:
            p=Image.new("RGB",(336,336),"white" if key=="white" else "gray") if key in ("white","gray") else image(self.images[key])
            pixels=self.proc.image_processor(p,return_tensors="pt").pixel_values.to("cuda",dtype=torch.float16)
            states=self.net.vision_tower(pixels,output_hidden_states=True).hidden_states[self.net.config.vision_feature_layer]
            assert self.net.config.vision_feature_select_strategy=="default"
            self.cache[key]=self.net.multi_modal_projector(states[:,1:])[0].cpu()
        return self.cache[key].to("cuda")

    @torch.inference_mode()
    def run(self,rows,keys=(),capture=False):
        if not rows:return (np.empty(0),{})
        order=sorted(range(len(rows)),key=lambda i:(rows[i]["img"] is not None,len(rows[i]["answer"])))
        result=np.zeros(len(rows))
        buf={k:[None]*len(rows) for k in keys}
        emb=self.net.language_model.model.embed_tokens
        for start in range(0,len(order),12):
            idx=order[start:start+12]
            vectors=[];pends=[];targets=[]
            for i in idx:
                row=rows[i];prompt=row["prompt"]
                ids=self.tok(prompt).input_ids
                full=ids if capture else self.tok(prompt+" "+row["answer"]).input_ids
                assert full[:len(ids)]==ids
                target=full[len(ids):]
                seq=emb(torch.tensor(full,device="cuda"))
                if row["img"] is not None:
                    pos=ids.index(self.net.config.image_token_index)
                    vi=self.pic(row["img"])
                    seq=torch.cat([seq[:pos],vi,seq[pos+1:]])
                vectors.append(seq);pends.append(len(seq)-len(target)-1);targets.append(target)
            size=max(map(len,vectors))
            batch=vectors[0].new_zeros((len(idx),size,vectors[0].shape[-1]))
            mask=torch.zeros((len(idx),size),device="cuda",dtype=torch.long)
            for j,v in enumerate(vectors):
                batch[j,:len(v)]=v;mask[j,:len(v)]=1
            last=torch.tensor(pends,device="cuda")
            batchid=torch.arange(len(idx),device="cuda")
            handles=[]
            def save(key):
                def hook(_,inputs,outputs):
                    ins=inputs[0][batchid,last].float().cpu()
                    outs=outputs[batchid,last].float().cpu()
                    for j,i in enumerate(idx):buf[key][i]=(ins[j],outs[j])
                return hook
            try:
                handles=[at(self.net,k).register_forward_hook(save(k)) for k in keys]
                hidden=self.net.language_model.model(inputs_embeds=batch,attention_mask=mask,use_cache=False).last_hidden_state
            finally:
                for h in handles:h.remove()
            if not capture:
                selections=[hidden[j,pend:pend+len(t)] for j,(pend,t) in enumerate(zip(pends,targets))]
                logits=self.net.language_model.lm_head(torch.cat(selections)).float()
                target=torch.tensor([x for t in targets for x in t],device="cuda")
                scores=-torch.nn.functional.cross_entropy(logits,target,reduction="none")
                means=[s.mean().exp().item() for s in scores.split(list(map(len,targets)))]
                result[idx]=means
        out={k:tuple(torch.stack(x).T.contiguous().cuda() for x in zip(*buf[k])) for k in keys}
        return result,out
