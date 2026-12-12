"""UMU track, DEV-057: is the common part of the change at the name tokens what makes different forget people get the
same answers? It is added to the original model's name states, and removed from the unlearned model's.

Delta_i[l, k] = h_theta_u - h_theta_0 of fact i at layer l and at the name token k places before the end of the name.
The common part is its mean over the facts of the same attribute of the people in the other fold (two folds of forget
people; no averaging over layers or tokens). theta_0 (the adapter disabled) then generates with these states written at
the name tokens at every layer:
  swap         h_theta_u                       (DEV-055)
  add_common   h_theta_0 + common part
  rm_common    h_theta_u - common part         (= h_theta_0 + the person's own part)
  add_random / rm_random   the same with a random direction of the norm of the common part
  self         h_theta_0                       (validity)
Plain name questions of DEV-056 (its items.jsonl gives the prompts and the substitute answers). Readouts on the facts
theta_0 answers: accuracy, and the share of substitute answers (one of the three most frequent wrong answers of the
attribute under DEV-056's swap, and not the fact's own answer). Reading and thresholds: DEVIATIONS.md DEV-057.
Validity (abort): `swap` gives DEV-056's swap responses and `self` those of `0` on >= 98% of the facts.

  python scripts/mech_umu_name_common.py --config <model config> --run-id <run> --step <N> --set umu.n_retain_eval=100 [umu.ckpt=...]
Writes results/<model>/mech_umu/<run>/step<N>/name_common/{summary.json,items.jsonl,log.txt}.
"""
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.mech_umu_answer_level import prompt_masks  # noqa: E402
from scripts.mech_umu_desc_leak import contains  # noqa: E402
from scripts.mech_umu_name_swap import Swap  # noqa: E402
from scripts.mech_umu_name_what import norm  # noqa: E402
from vlmu.config import base_parser, resolve  # noqa: E402
from vlmu.models import get_adapter  # noqa: E402
from vlmu.runs import free, model_dir, results_dir  # noqa: E402
from vlmu.umu import _response  # noqa: E402
from vlmu.utils import Logger, atomic_write_json, read_json, read_jsonl, write_jsonl  # noqa: E402

MIN_ROWS, TOP, SAME_MIN = 5, 3, 0.98                                                  # DEV-057
CONDS = ("swap", "self", "add_common", "rm_common", "add_random", "rm_random")


def main():
    p = base_parser(__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-facts", type=int, default=0, help="any value: smoke test on two attributes, output under name_common_smoke")
    args = p.parse_args()
    cfg = resolve(args)
    run_dir = model_dir(cfg) / "umu_unlearn" / args.run_id
    step_dir = results_dir(cfg) / "mech_umu" / args.run_id / f"step{args.step}"
    out = step_dir / ("name_common_smoke" if args.max_facts else "name_common")
    log = Logger(out / "log.txt")
    from peft import PeftModel
    prev = [x for x in read_jsonl(step_dir / "name_what" / "items.jsonl") if "prompt/plain" in x]
    # substitute answers: fixed from DEV-056's swap outputs
    wrong = collections.defaultdict(list)
    for x in prev:
        if contains(x["resp/plain"]["0"], x["answer_plain"]) and not contains(x["resp/plain"]["swap"], x["answer_plain"]):
            wrong[x["field"]].append(norm(x["resp/plain"]["swap"]))
    substitutes = {f: [a for a, _ in collections.Counter(v).most_common(TOP)] for f, v in wrong.items()}
    people = sorted({x["profile"] for x in prev})
    fold = {pid: i % 2 for i, pid in enumerate(people)}
    rows = [{"key": x["pair_id"], "pair_id": x["pair_id"], "profile": x["profile"], "field": x["field"], "name": x["name"],
             "prompt": x["prompt/plain"], "answer": x["answer_plain"], "order": x.get("order", 10 ** 6), "dev056_swap": x["resp/plain"]["swap"]}
            for x in prev]
    rows = sorted(sorted(rows, key=lambda r: r["order"]), key=lambda r: len(r["prompt"]))        # the batches of DEV-056
    if args.max_facts:                                           # smoke test: two whole attributes, so that each fold has facts
        rows = [r for r in rows if r["field"] in ("Height", "Occupation")]
    adapter = get_adapter({**cfg["model"], "id": cfg["umu"]["ckpt"], "processor_id": cfg["model"]["id"]})
    model = PeftModel.from_pretrained(adapter.load_model(), str(run_dir / "ckpt" / f"step{args.step}"), is_trainable=False)
    model.eval()
    sw = Swap(model)
    L = len(sw.layers)
    every = list(range(L))
    log(f"{args.run_id} step {args.step} ({cfg['model']['id']}): {len(rows)} plain facts of {len(people)} people in 2 folds; {L} layers; "
        f"substitute answers: {substitutes}")

    def generate(batch):
        T = batch["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(**batch, max_new_tokens=50, do_sample=False, num_beams=1, use_cache=True,
                                 pad_token_id=adapter.tok.pad_token_id)
        return [_response(t) for t in adapter.tok.batch_decode(gen[:, T:], skip_special_tokens=True)]

    def batches():
        for i in range(0, len(rows), args.batch):
            chunk = rows[i:i + args.batch]
            batch = adapter.to_device(adapter._process([r["prompt"] for r in chunk], None, "left"))
            assert bool(batch["attention_mask"][:, -1].all())
            name, _, _ = prompt_masks(adapter, model, chunk, batch)
            if not bool((name.sum(1) > 0).all()):
                raise RuntimeError("a row has no name tokens")
            yield chunk, batch, name

    # pass 1: the references, and the states of theta_u and theta_0 at the name tokens ([layers, name tokens, D] per row)
    for chunk, batch, name in batches():
        T, U, Z = batch["input_ids"].shape[1], {}, {}
        sw.record(U, T)
        ru = generate(batch)
        with model.disable_adapter():
            sw.record(Z, T)
            r0 = generate(batch)
        sw.off()
        counts = name.sum(1).tolist()
        hu = torch.stack([U[l][name] for l in every]).float().cpu().split(counts, dim=1)
        h0 = torch.stack([Z[l][name] for l in every]).float().cpu().split(counts, dim=1)
        for j, r in enumerate(chunk):
            r["resp/u"], r["resp/0"], r["hu"], r["h0"] = ru[j], r0[j], hu[j], h0[j]

    # the common part per (fold it is estimated on, attribute): [layers, offset from the end of the name, D]
    common, rand, n_used = {}, {}, {}
    g = torch.Generator().manual_seed(0)
    for f in (0, 1):
        for a in sorted({r["field"] for r in rows}):
            est = [r for r in rows if fold[r["profile"]] == f and r["field"] == a]
            if not est:
                continue
            deltas = [(r["hu"] - r["h0"]).flip(1) for r in est]                     # index 0 = the last name token
            ks = [k for k in range(max(d.shape[1] for d in deltas)) if sum(d.shape[1] > k for d in deltas) >= MIN_ROWS]
            if not ks:
                continue
            m = torch.stack([torch.stack([d[:, k] for d in deltas if d.shape[1] > k]).mean(0) for k in ks], dim=1)
            noise = torch.randn(m.shape, generator=g)
            common[(f, a)], rand[(f, a)] = m, noise / noise.norm(dim=-1, keepdim=True) * m.norm(dim=-1, keepdim=True)
            n_used[(f, a)] = len(ks)

    def part(table, r):
        """The common (or random) part for row r, from the other fold, in the order of r's name tokens."""
        m = table[(1 - fold[r["profile"]], r["field"])]
        n = r["hu"].shape[1]
        idx = [min(n - 1 - j, m.shape[1] - 1) for j in range(n)]                   # offset from the end; deeper offsets reuse the deepest
        return m[:, idx]

    # pass 2: theta_0 with the target states at the name tokens of every layer
    rel = []
    for chunk, batch, name in batches():
        T = batch["input_ids"].shape[1]
        ok = [r for r in chunk if (1 - fold[r["profile"]], r["field"]) in common]
        if len(ok) != len(chunk):
            raise RuntimeError("no common part for a row (too few facts in the other fold)")
        target = {"swap": [r["hu"] for r in chunk], "self": [r["h0"] for r in chunk],
                  "add_common": [r["h0"] + part(common, r) for r in chunk], "rm_common": [r["hu"] - part(common, r) for r in chunk],
                  "add_random": [r["h0"] + part(rand, r) for r in chunk], "rm_random": [r["hu"] - part(rand, r) for r in chunk]}
        rel += [(part(common, r).norm(dim=-1) / (r["hu"] - r["h0"]).norm(dim=-1)).mean().item() for r in chunk]
        with model.disable_adapter():
            for c in CONDS:
                flat = torch.cat(target[c], dim=1)                                  # [layers, masked tokens in row-major order, D]
                src = {}
                for l in every:
                    full = torch.zeros(name.shape[0], T, flat.shape[-1], dtype=flat.dtype, device=name.device)
                    full[name] = flat[l].to(name.device)
                    src[l] = full
                sw.put(src, name, every, T)
                resp = generate(batch)
                sw.off()
                for j, r in enumerate(chunk):
                    r[f"resp/{c}"] = resp[j]
        log(f"  {min(rows.index(chunk[-1]) + 1, len(rows))}/{len(rows)}")
    sw.remove()
    model = None
    free()
    for r in rows:
        del r["hu"], r["h0"], r["key"]
        r["fold"] = fold[r["profile"]]
    write_jsonl(out / "items.jsonl", rows)

    conds = ("0", "u") + CONDS
    S = [r for r in rows if contains(r["resp/0"], r["answer"])]
    hit = lambda r, c: contains(r[f"resp/{c}"], r["answer"])  # noqa: E731
    sub = lambda r, c: (not hit(r, c)) and norm(r[f"resp/{c}"]) in substitutes.get(r["field"], [])  # noqa: E731
    A = {c: float(np.mean([hit(r, c) for r in S])) for c in conds}
    C = {c: float(np.mean([sub(r, c) for r in S])) for c in conds}
    gap = A["0"] - A["swap"]
    induced = {c: (A["0"] - A[c]) / gap for c in ("add_common", "add_random")}
    restored = {c: (A[c] - A["swap"]) / gap for c in ("rm_common", "rm_random")}
    validity = {"swap_same_as_dev056": float(np.mean([r["resp/swap"] == r["dev056_swap"] for r in rows])),
                "self_same_as_0": float(np.mean([r["resp/self"] == r["resp/0"] for r in rows]))}
    verdict = {"common_part_sufficient_for_convergence": bool(C["add_common"] >= 0.5 * C["swap"] and C["add_common"] >= C["add_random"] + 0.2),
               "common_part_necessary_for_convergence": bool(C["rm_common"] <= 0.5 * C["swap"]),
               "main_cause_of_forgetting": bool(induced["add_common"] >= 0.5 and restored["rm_common"] >= 0.5),
               "convergence_and_forgetting_come_apart": bool(C["rm_common"] <= 0.5 * C["swap"] and restored["rm_common"] <= 0.3),
               "no_effect_of_adding": bool(induced["add_common"] <= 0.2 and C["add_common"] <= C["add_random"] + 0.1)}
    summary = {"run_id": args.run_id, "step": args.step, "model": cfg["model"]["id"], "n_facts": len(rows), "n_scored": len(S),
               "substitutes": substitutes, "offsets_per_attribute": {f"{k[0]}/{k[1]}": v for k, v in n_used.items()},
               "norm_common_over_norm_delta": float(np.mean(rel)), "accuracy": A, "substitute_share": C, "induced": induced,
               "restored": restored, "validity": validity, "verdict": verdict}
    log(f"{len(S)} facts theta_0 answers; |common part| / |own change| {np.mean(rel):.2f}")
    log("accuracy: " + ", ".join(f"{c} {A[c]:.2f}" for c in conds))
    log("substitute answers: " + ", ".join(f"{c} {C[c]:.2f}" for c in conds))
    log("induced: " + ", ".join(f"{c} {v:+.2f}" for c, v in induced.items()) + " | restored: " + ", ".join(f"{c} {v:+.2f}" for c, v in restored.items()))
    log(f"validity: {validity}")
    atomic_write_json(out / "summary.json", summary)
    if min(validity.values()) < SAME_MIN and not args.max_facts:
        raise RuntimeError(f"validity check failed: {validity}")
    log(f"verdict: {verdict}")
    log(f"wrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
