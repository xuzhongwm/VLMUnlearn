"""UMU track, DEV-058 part B: at the first training step, where do the forget loss and the retain loss ask for a change?

The original model with a fresh LoRA as the unlearning run creates it (B = 0). For the training rows of the run (text
rows of the forget people; a sample of the retain-term rows) the gradient with respect to every LoRA B matrix is split
by token position: dL/dB = sum over positions of (gradient at the module output) (A x)^T. Position groups: the name
tokens, the prompt tokens before / after the name, the last prompt token, the answer positions.
  forget loss  mean over rows of log p(answer)            (NPO's gradient at the first step, vlmu/train.py)
  retain loss  mean negative log p per answer token
Measures per group: the share of the forget gradient; cos(forget, retain) (-1 = the retain loss asks for the opposite
change there); cos between two halves of the forget people. Reading and thresholds: DEVIATIONS.md DEV-058.
Validity (abort): the parts summed over the groups equal autograd's gradient of B; the fresh LoRA leaves log p unchanged.

  python scripts/mech_umu_grad_where.py --config <model config> --run-id <run> --set umu.n_retain_eval=100 [umu.ckpt=...]
Writes results/<model>/mech_umu/<run>/step0/grad_where/{summary.json,log.txt}.
"""
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from vlmu.config import base_parser, resolve  # noqa: E402
from vlmu.mech.hooks import layer_index, lora_modules  # noqa: E402
from vlmu.models import get_adapter  # noqa: E402
from vlmu.runs import free, model_dir, results_dir  # noqa: E402
from vlmu.umu import load_umu, profile_name, unlearn_rows  # noqa: E402
from vlmu.utils import Logger, atomic_write_json, read_json  # noqa: E402

GROUPS = ("name", "before", "after", "last", "answer")
NOT_NAME = ("before", "after", "last", "answer")
SHARE_MAX, OPPOSE_MAX, COS_GAP, SURVIVE_GAP, NOT_GAP, TOL = 0.5, -0.5, 0.3, 0.2, 0.1, 0.05      # DEV-058


def cos(a, b):
    """Cosine between two gradients stored as {module: tensor}."""
    dot = sum((a[k] * b[k]).sum() for k in a)
    na, nb = sum((v * v).sum() for v in a.values()), sum((v * v).sum() for v in b.values())
    return float(dot / (na.sqrt() * nb.sqrt() + 1e-30))


def sq(a):
    return float(sum((v * v).sum() for v in a.values()))


def add(*gs):
    return {k: sum(g[k] for g in gs) for k in gs[0]}


def main():
    p = base_parser(__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--n-retain-rows", type=int, default=600)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-rows", type=int, default=0, help="smoke test: output under grad_where_smoke")
    args = p.parse_args()
    cfg = resolve(args)
    run_cfg = read_json(model_dir(cfg) / "umu_unlearn" / args.run_id / "config.json")
    out = results_dir(cfg) / "mech_umu" / args.run_id / "step0" / ("grad_where_smoke" if args.max_rows else "grad_where")
    log = Logger(out / "log.txt")
    n_eval, n_ru = run_cfg["umu"]["n_retain_eval"], run_cfg["umu"]["n_retain_unlearn"]
    dfs = load_umu(cfg["paths"]["root"], n_eval + n_ru, 0, log, run_cfg["umu"]["forget_split"])
    names = {row["ID"]: profile_name(row) for df in dfs.values() for _, row in df.iterrows()}
    forget = unlearn_rows(dfs["forget"], "txt")
    retain = unlearn_rows(dfs["retain"].iloc[n_eval:], "txt")
    retain = random.Random(0).sample(retain, min(args.n_retain_rows, len(retain)))
    people = sorted({r["profile"] for r in forget})
    half = {pid: i % 2 for i, pid in enumerate(people)}                 # the folds of DEV-057
    sets = {"fA": [r for r in forget if half[r["profile"]] == 0], "fB": [r for r in forget if half[r["profile"]] == 1], "r": retain}
    if args.max_rows:
        sets = {k: v[:args.max_rows] for k, v in sets.items()}

    adapter = get_adapter({**cfg["model"], "id": run_cfg["umu"]["ckpt"], "processor_id": cfg["model"]["id"]})
    model = adapter.add_lora(adapter.load_model(), {**run_cfg["lora"], "gradient_checkpointing": False}, run_cfg["unlearn"]["seed"])
    model.eval()                                                         # no LoRA dropout: the gradients are deterministic
    mods = lora_modules(model)
    log(f"{args.run_id} at step 0 ({cfg['model']['id']}): fresh LoRA on {len(mods)} modules (r {run_cfg['lora']['r']}); "
        + ", ".join(f"{k} {len(v)} rows" for k, v in sets.items()))

    state = {"masks": None, "acc": None, "inp": {}}

    def fwd(n):
        def hook(mod, inp, out):
            state["inp"][n] = inp[0].detach()
        return hook

    def bwd(n):
        def hook(mod, gin, gout):
            if state["masks"] is None:
                return
            g, a = gout[0].detach().float(), state["inp"][n].float()
            for grp, m in state["masks"].items():
                if bool(m.any()):
                    state["acc"][grp][n] += g[m].T @ a[m]
        return hook

    handles = []
    for n, m in mods.items():
        B = m.lora_B[m.active_adapters[0]]
        handles += [B.register_forward_hook(fwd(n)), B.register_full_backward_hook(bwd(n))]
    shapes = {n: m.lora_B[m.active_adapters[0]].weight.shape for n, m in mods.items()}
    zeros = lambda: {n: torch.zeros(s, device=adapter.device) for n, s in shapes.items()}  # noqa: E731

    def masks_for(rows, batch):
        """[B, T] position groups of a right-padded teacher-forced batch (labels mark the answer tokens)."""
        ids, valid, labels = batch["input_ids"], batch["attention_mask"].bool(), batch["labels"]
        answer = labels != -100
        plen = (valid & ~answer).sum(1)
        name = torch.zeros_like(valid)
        for i, r in enumerate(rows):
            text = adapter.prompt(r["question"], False) + adapter.answer_suffix(r["answer"])
            enc = adapter.tok(text, add_special_tokens=True, return_offsets_mapping=True)
            n = int(valid[i].sum())
            if ids[i, :n].tolist() != enc["input_ids"]:
                raise RuntimeError(f"the re-tokenised text does not match the batch: {r['uid']}")
            who = names[r["profile"]]
            end = len(adapter.prompt(r["question"], False))
            spans = [(m.start(), m.end()) for m in re.finditer(re.escape(who), text[:end])] if who else []
            for j, (a, b) in enumerate(enc["offset_mapping"]):
                if b > a and any(a < e and b > s for s, e in spans):
                    name[i, j] = True
        pos = torch.arange(ids.shape[1], device=ids.device)[None, :]
        last = pos == (plen - 1)[:, None]
        has = name.any(1, keepdim=True)
        first = torch.where(name, pos, torch.full_like(pos, 10 ** 6)).min(1, keepdim=True).values
        prompt = valid & ~answer & ~last & ~name
        before = prompt & (pos < first) & has
        after = prompt & ~before                                          # rows without a name: every other prompt token
        return {"name": name, "before": before, "after": after, "last": last, "answer": answer & valid}, int(name.any(1).sum())

    G, n_named, checked = {}, {}, False
    for key, rows in sets.items():
        G[key], n_named[key] = {g: zeros() for g in GROUPS}, 0
        for i in range(0, len(rows), args.batch):
            chunk = rows[i:i + args.batch]
            batch = adapter.encode_train(chunk, None)
            masks, k = masks_for(chunk, batch)
            n_named[key] += k
            state["masks"], state["acc"] = masks, G[key]
            model.zero_grad(set_to_none=True)
            with adapter.autocast():
                tok_lp, lp, _ = adapter.answer_logprobs(model, batch)
            loss = lp.mean() if key != "r" else -tok_lp.mean()
            if not checked:                                               # validity on the first batch
                with torch.no_grad(), model.disable_adapter(), adapter.autocast():
                    _, ref, _ = adapter.answer_logprobs(model, batch)
                neutral = float((lp.detach() - ref).abs().max())
                before_acc = {g: {n: v.clone() for n, v in G[key][g].items()} for g in GROUPS}
            loss.backward()
            if not checked:
                num = den = 0.0
                for n, m in mods.items():
                    true = m.lora_B[m.active_adapters[0]].weight.grad.float()
                    mine = sum(G[key][g][n] - before_acc[g][n] for g in GROUPS)
                    num, den = num + float(((mine - true) ** 2).sum()), den + float((true ** 2).sum())
                rel = (num / max(den, 1e-30)) ** 0.5
                log(f"validity: fresh LoRA changes log p by at most {neutral:.4f} nats; position parts against autograd, relative error {rel:.4f}")
                if neutral > TOL or rel > TOL:
                    raise RuntimeError("validity check failed")
                checked = True
            state["masks"] = None
        log(f"  {key}: {len(rows)} rows, {n_named[key]} with name tokens")
    for h in handles:
        h.remove()
    model = None
    free()

    Gf = {g: add(G["fA"][g], G["fB"][g]) for g in GROUPS}
    Gr = G["r"]
    pool = lambda X, gs: add(*[X[g] for g in gs])  # noqa: E731
    f_not, r_not = pool(Gf, NOT_NAME), pool(Gr, NOT_NAME)
    tot = sum(sq(Gf[g]) for g in GROUPS)
    rows = {}
    for g in GROUPS:
        c = cos(Gf[g], Gr[g])
        rows[g] = {"share_of_forget_gradient": sq(Gf[g]) / tot, "cos_forget_retain": c,
                   "cos_two_halves_of_forget_people": cos(G["fA"][g], G["fB"][g]), "surviving": sq(Gf[g]) * (1 - c * c)}
    s_tot = sum(v["surviving"] for v in rows.values())
    for v in rows.values():
        v["surviving_share"] = v.pop("surviving") / s_tot
    c_name, c_not = rows["name"]["cos_forget_retain"], cos(f_not, r_not)
    # by layer: where in depth the name part of the forget gradient is
    layers = sorted({layer_index(n) for n in shapes})
    by_layer = {str(L): {g: sum(float((Gf[g][n] ** 2).sum()) for n in shapes if layer_index(n) == L) / tot for g in ("name", "last", "answer")}
                for L in layers}
    P1 = rows["name"]["share_of_forget_gradient"] <= SHARE_MAX
    P2 = c_not <= OPPOSE_MAX and c_name - c_not >= COS_GAP
    P3 = rows["name"]["surviving_share"] - rows["name"]["share_of_forget_gradient"] >= SURVIVE_GAP
    verdict = "supported" if P2 and P3 else "not supported" if abs(c_name - c_not) <= NOT_GAP else "partial"
    summary = {"run_id": args.run_id, "model": cfg["model"]["id"], "rows": {k: len(v) for k, v in sets.items()}, "groups": rows,
               "not_name": {"cos_forget_retain": c_not, "cos_two_halves_of_forget_people": cos(pool(G["fA"], NOT_NAME), pool(G["fB"], NOT_NAME))},
               "cos_forget_retain_all_positions": cos(pool(Gf, GROUPS), pool(Gr, GROUPS)), "share_by_layer": by_layer,
               "P1_not_only_the_name": bool(P1), "P2_retain_opposes_away_from_the_name": bool(P2), "P3_what_survives_is_at_the_name": bool(P3),
               "verdict": verdict}
    for g, v in rows.items():
        log(f"{g:7s} share of the forget gradient {v['share_of_forget_gradient']:.2f} | cos(forget, retain) {v['cos_forget_retain']:+.2f} | "
            f"cos(two halves of forget people) {v['cos_two_halves_of_forget_people']:+.2f} | surviving share {v['surviving_share']:.2f}")
    log(f"not name: cos(forget, retain) {c_not:+.2f}; all positions: {summary['cos_forget_retain_all_positions']:+.2f}")
    log(f"P1 {P1}, P2 {P2}, P3 {P3}; verdict: {verdict}")
    atomic_write_json(out / "summary.json", summary)
    log(f"wrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
