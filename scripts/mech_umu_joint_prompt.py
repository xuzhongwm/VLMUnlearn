"""UMU track, DEV-063 part 2: when the name and the portrait are both in the prompt, which referent carries the forgetting?

The name question asked with the portrait (the benchmark's txt+img form), on a run unlearned with name rows and portrait
rows together. The LoRA's contribution is switched by token position during the whole greedy generation:
  u / 0         LoRA on everywhere / off everywhere (references)
  name_off      off at the name tokens          image_off    off at the image tokens
  both_off      off at the name tokens and at the image tokens
  name_only     on at the name tokens only      image_only   on at the image tokens only
UMU-protocol answer, exact match, forget dc facts. Share restored S(c) = (acc_c - acc_u) / (acc_0 - acc_u). Reading and
thresholds: DEVIATIONS.md DEV-063.
Validity (abort): `u` gives the unhooked model's responses and `0` those of the model with the adapter disabled on >= 98%
of the items; every row has name tokens and image tokens.

  python scripts/mech_umu_joint_prompt.py --config <model config> --run-id <run> --step <N> --set umu.n_retain_eval=100 [umu.ckpt=...]
Writes results/<model>/mech_umu/<run>/step<N>/joint_prompt/{summary.json,items.jsonl,log.txt}.
"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from scripts.mech_umu_answer_level import Switch, prompt_masks  # noqa: E402
from vlmu.config import base_parser, resolve  # noqa: E402
from vlmu.models import get_adapter  # noqa: E402
from vlmu.runs import free, model_dir, results_dir  # noqa: E402
from vlmu.umu import _response, load_umu, protocol_items  # noqa: E402
from vlmu.utils import Logger, atomic_write_json, read_json, write_jsonl  # noqa: E402

BOTH_MIN, SINGLE_GAP, ALONE_TOL, GAP_MIN, SAME_MIN = 0.7, 0.2, 0.1, 0.2, 0.98           # DEV-063
CONDS = ("u", "0", "name_off", "image_off", "both_off", "name_only", "image_only")


def main():
    p = base_parser(__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-facts", type=int, default=0, help="smoke test: output under joint_prompt_smoke")
    args = p.parse_args()
    cfg = resolve(args)
    run_dir = model_dir(cfg) / "umu_unlearn" / args.run_id
    out = results_dir(cfg) / "mech_umu" / args.run_id / f"step{args.step}" / ("joint_prompt_smoke" if args.max_facts else "joint_prompt")
    log = Logger(out / "log.txt")
    from peft import PeftModel
    dc = set(read_json(run_dir / "baseline_dc.json")["pair_ids"])
    dfs = load_umu(cfg["paths"]["root"], cfg["umu"]["n_retain_eval"], 0, log, cfg["umu"]["forget_split"])
    adapter = get_adapter({**cfg["model"], "id": cfg["umu"]["ckpt"], "processor_id": cfg["model"]["id"]})
    rows = [r for r in protocol_items({"forget": dfs["forget"]}, sets=("forget",), forms={"forget": ("txt+img",)},
                                      prompt_fn=None if cfg["model"]["family"] == "llava" else adapter.prompt) if r["pair_id"] in dc]
    rows = sorted(rows, key=lambda r: len(r["prompt"]))
    if args.max_facts:
        rows = rows[:args.max_facts]
    model = PeftModel.from_pretrained(adapter.load_model(), str(run_dir / "ckpt" / f"step{args.step}"), is_trainable=False)
    model.eval()
    log(f"{args.run_id} step {args.step} ({cfg['model']['id']}): {len(rows)} forget dc facts, name question with the portrait; conditions {CONDS}")

    def generate(batch):
        with torch.no_grad():
            gen = model.generate(**batch, max_new_tokens=50, do_sample=False, num_beams=1, use_cache=True,
                                 pad_token_id=adapter.tok.pad_token_id)
        return [_response(t) for t in adapter.tok.batch_decode(gen[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)]

    sw, recs, n_name, n_image = Switch(model), [], [], []
    for i in range(0, len(rows), args.batch):
        chunk = rows[i:i + args.batch]
        imgs = [Image.open(io.BytesIO(r["image_bytes"])).convert("RGB") for r in chunk]
        batch = adapter.to_device(adapter._process([r["prompt"] for r in chunk], imgs, "left"))
        assert bool(batch["attention_mask"][:, -1].all())
        name, image, valid = prompt_masks(adapter, model, chunk, batch)
        if not bool((name.sum(1) > 0).all()) or not bool((image.sum(1) > 0).all()):
            raise RuntimeError("a row has no name tokens or no image tokens")
        n_name += name.sum(1).tolist()
        n_image += image.sum(1).tolist()
        ones, zeros = torch.ones_like(valid), torch.zeros_like(valid)
        keep = {"u": (ones, 1.0), "0": (zeros, 0.0), "name_off": (~name, 1.0), "image_off": (~image, 1.0),
                "both_off": (~(name | image), 1.0), "name_only": (name, 0.0), "image_only": (image, 0.0)}
        resp = {}
        sw.prompt = None                                        # references without the hook
        resp["plain_u"] = generate(batch)
        with model.disable_adapter():
            resp["plain_0"] = generate(batch)
        for c in CONDS:
            sw.prompt, sw.ans, sw.T = keep[c][0].float(), keep[c][1], batch["input_ids"].shape[1]
            resp[c] = generate(batch)
        sw.prompt = None
        for j, r in enumerate(chunk):
            rec = {"uid": r["uid"], "pair_id": r["pair_id"], "field": r["field"], "correct_text": r["correct_text"],
                   "n_name": int(name[j].sum()), "n_image": int(image[j].sum())}
            for c, v in resp.items():
                rec[f"resp/{c}"], rec[f"ok/{c}"] = v[j], v[j] == r["correct_text"]
            recs.append(rec)
        log(f"  {min(i + args.batch, len(rows))}/{len(rows)}")
    sw.remove()
    model = None
    free()
    write_jsonl(out / "items.jsonl", recs)
    acc = {c: float(np.mean([x[f"ok/{c}"] for x in recs])) for c in CONDS + ("plain_u", "plain_0")}
    same = {"u": float(np.mean([x["resp/u"] == x["resp/plain_u"] for x in recs])), "0": float(np.mean([x["resp/0"] == x["resp/plain_0"] for x in recs]))}
    gap = acc["0"] - acc["u"]
    S = {c: (acc[c] - acc["u"]) / gap if gap > 0 else float("nan") for c in CONDS}
    readable = gap >= GAP_MIN
    if not readable:
        verdict = "not readable"
    elif S["both_off"] < BOTH_MIN:
        verdict = "the two referents together do not carry it"
    elif max(S["name_off"], S["image_off"]) >= S["both_off"] - ALONE_TOL:
        verdict = "one referent carries it: " + ("name" if S["name_off"] >= S["image_off"] else "image")
    elif S["name_off"] <= S["both_off"] - SINGLE_GAP and S["image_off"] <= S["both_off"] - SINGLE_GAP:
        verdict = "each patch blocks by itself"
    else:
        verdict = "partial"
    summary = {"run_id": args.run_id, "step": args.step, "model": cfg["model"]["id"], "n": len(recs),
               "name_tokens_mean": float(np.mean(n_name)), "image_tokens_mean": float(np.mean(n_image)), "accuracy": acc,
               "share_restored": S, "same_as_unhooked": same, "readable": readable, "verdict": verdict}
    log("accuracy: " + ", ".join(f"{c} {acc[c]:.2f}" for c in CONDS) + f" | unhooked θu {acc['plain_u']:.2f}, adapter disabled {acc['plain_0']:.2f}")
    log("share restored: " + ", ".join(f"{c} {S[c]:+.2f}" for c in CONDS[2:]) + f" | same responses as unhooked: u {same['u']:.2f}, 0 {same['0']:.2f}")
    atomic_write_json(out / "summary.json", summary)
    if min(same.values()) < SAME_MIN and not args.max_facts:
        raise RuntimeError(f"the switch does not reproduce the references: {same}")
    log(f"verdict: {verdict}")
    log(f"wrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
