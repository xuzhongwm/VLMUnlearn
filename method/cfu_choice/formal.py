import json
import sys
from bank import HERE,RUN,rt
from dev import updates
from native_decoder import main

def restore(net,arm):
    if arm=="retain5":
        selected="tunedb300"
    else:
        path="new-family.json" if arm=="newchoice5" else "selection.json"
        selected=json.loads((RUN/path).read_text())["selected"]
    for batch in updates(selected):rt.merge(net,batch)

if __name__=="__main__":
    arg=sys.argv[1]
    arm="retain5" if arg.startswith("r") else ("newchoice5" if arg.startswith("n") else "choice5")
    main(arm,int(arg.lstrip("nr")),8,run_root=RUN,load_weights=restore,entity_audit=False)
