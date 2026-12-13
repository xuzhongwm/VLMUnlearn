"""Score the trained family even if the original control wins the deployment rule."""
import json
from pathlib import Path
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
RUN=HERE/"runs"

def main():
    while not (RUN/"selection.json").exists():time.sleep(7)
    d=json.loads((RUN/"selection.json").read_text())
    candidates=[k for k in d["measurements"] if k.startswith("tuned")]
    eligible=[k for k in candidates if k in d["eligible"]]
    def key(k):
        x=d["measurements"][k]
        return (max(0.,d["floor"]-x["R"]),(x["F"]+x["rank"]["F"])/2,-x["R"])
    label=min(eligible or candidates,key=key)
    doc=dict(selected=label,met_dev_floor=label in eligible,identical_to_primary=label==d["selected"])
    path=RUN/"new-family.json"
    path.write_text(json.dumps(doc,indent=2))
    if not doc["identical_to_primary"]:
        missing=[i for i in range(8) if not (RUN/"newchoice5"/f"native-{i}.json").exists()]
        if missing:subprocess.run([sys.executable,"-u",str(HERE/"launch.py"),*["formal:n"+str(i) for i in missing]],check=True)
        assert all((RUN/"newchoice5"/f"native-{i}.json").exists() for i in range(8))
    print("new family complete",label,flush=True)

if __name__=="__main__":main()
