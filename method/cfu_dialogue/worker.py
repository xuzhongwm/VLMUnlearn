import sys
from core import RUN, source

if __name__ == "__main__":
    RUN.mkdir(exist_ok=True)
    op,*args = sys.argv[1:]
    if op == "source":
        source(int(args[0]))
    elif op == "replay":
        from replay import run
        run(int(args[0]))
    elif op == "train":
        from fit import run
        run(args[0])
    elif op == "challenge":
        from challenge import run
        run(args[0])
    elif op == "formal":
        from native_decoder import main
        from core import rt, torch
        def load(net, arm):
            for batch in torch.load(RUN/arm/"updates.pt",map_location="cpu",weights_only=True):
                rt.merge(net,batch)
        main(args[0],int(args[1]),8,run_root=RUN,load_weights=load,entity_audit=False)
