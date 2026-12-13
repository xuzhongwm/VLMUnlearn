from pathlib import Path
import ast
import functools
import hashlib
import json
import sys
from io import BytesIO

import pyarrow.parquet as pq
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

def load(split):
    rows = pq.ParquetFile(HERE/"data"/(split+".parquet")).read().to_pylist()
    for d in rows:
        for key in ("Biography","Classify","Generation","Cloze","MM_QA","UM_QA"):
            if key in d:
                d[key]=ast.literal_eval(d[key])
        d["uid"]=("r-" if split=="real_person" else "f-")+str(d["ID"])
    return rows

def image(d):
    return Image.open(BytesIO(d["image"]["bytes"])).convert("RGB")

def atomic(p, data):
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    temp.replace(p)

def model(attention="sdpa"):
    from tokenizer_compat import prepare
    from transformers import CLIPImageProcessor,LlamaTokenizerFast,LlavaProcessor,LlavaForConditionalGeneration
    folder=ROOT/"assets/model"
    tok=LlamaTokenizerFast.from_pretrained(folder,local_files_only=True,tokenizer_file=str(prepare()))
    tok.padding_side="left"
    processor=LlavaProcessor(image_processor=CLIPImageProcessor.from_pretrained(folder),tokenizer=tok)
    net=LlavaForConditionalGeneration.from_pretrained(folder,local_files_only=True,torch_dtype=torch.float16,
                    attn_implementation=attention,low_cpu_mem_usage=True).to("cuda").eval()
    return net,processor

def at(net,key):
    level, projection=key.split("/")
    return net.language_model.model.layers[int(level)].get_submodule(projection)

@torch.inference_mode()
def merge(net, updates):
    # Do a single FP32 sum before rounding each edited weight back to its original dtype.
    for key in sorted({x[0] for x in updates}):
        w=at(net,key).weight
        temp=w.float()
        for k,left,right,scale in updates:
            if k==key:
                temp.addmm_(left.to(w.device).float(),right.to(w.device).float(),alpha=float(scale))
        w.copy_(temp)

def restore_edit(net, arm):
    rounds=torch.load(HERE/"runs"/arm/"updates.pt",map_location="cpu",weights_only=True)
    for updates in rounds:
        merge(net,updates)

def digest(d):
    pieces=[d[k] for k in ("Classify","Cloze","Generation")]
    return hashlib.sha256(json.dumps(pieces,sort_keys=True).encode()+d["image"]["bytes"]).hexdigest()
