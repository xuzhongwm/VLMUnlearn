import sys
import time
import json
import torch
from runtime import HERE,RUN,merge
sys.path.insert(0,str(HERE))
from native_decoder import main

def restore(net,_):
    while not (RUN/"deployment.json").exists():time.sleep(4)
    choice=json.loads((RUN/"deployment.json").read_text())
    for updates in torch.load(RUN/choice["source"],map_location="cpu",weights_only=True):merge(net,updates)

if __name__=="__main__":
    main("cfu5",int(sys.argv[1]),8,run_root=RUN,load_weights=restore,entity_audit=False)
