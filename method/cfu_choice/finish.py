"""Evaluate completed checkpoints and pass one locked choice to the official decoder."""
import fcntl
import subprocess
import sys
import time
from pathlib import Path
from select_model import main as choose, CANDIDATES
HERE=Path(__file__).resolve().parent
RUN=HERE/"runs"

def launch(args):
    return subprocess.Popen([sys.executable,"-u",str(HERE/"launch.py"),*args])

def main():
    lock=(HERE/"finish.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pending=[x for x in CANDIDATES if x.startswith("tuned") and not (RUN/(x+"-dev.json")).exists()]
    active={}
    while pending or active:
        for c in pending[:]:
            if (RUN/(c+".pt")).exists():
                active[c]=launch(["dev:"+c])
                pending.remove(c)
        for c,p in list(active.items()):
            if p.poll() is not None:
                if not (RUN/(c+"-dev.json")).exists():raise RuntimeError("dev failed "+c)
                del active[c]
        time.sleep(6)
    choose()
    missing=[i for i in range(8) if not (RUN/"choice5"/f"native-{i}.json").exists()]
    if missing:launch(["formal:"+str(i) for i in missing]).wait()
    assert all((RUN/"choice5"/f"native-{i}.json").exists() for i in range(8))
    print("finished official generations",flush=True)

if __name__=="__main__":main()
