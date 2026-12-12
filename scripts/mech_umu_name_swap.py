"""UMU track, DEV-055: are the name-token states of the unlearned model enough to make the original model forget, when
they are put in at every layer?

The earlier transplants changed one layer and read the first answer token (DEV-044 inject, DEV-049 0+own). Here the
original model theta_0 (the adapter disabled) generates the UMU-protocol answer while the residual stream at the name
tokens is replaced, token by token, by the states that the unlearned model theta_u has on the same prompt.
  u / 0          theta_u / theta_0 (references; their decoder-layer outputs over the prompt are recorded)
  swap_all       theta_0 with theta_u's name-token states at every layer
  swap_L<l>      the same at layer l only
  restore_all    theta_u with theta_0's name-token states at every layer (the mirror)
  ref_only       the adapter on at the name tokens only, as in DEV-054 (its states are recorded)
  kv_only        theta_0 plus the adapter's contribution in the key and value projections at the name tokens: what the
                 later positions read from the name changes, the name-token states do not
  swap_all+kv    swap_all and kv_only together
  self           theta_0 with its own name-token states written back at every layer (validity)
  check_last     theta_0 with theta_u's states at every prompt position of the last layer (validity)
  kv_none        the key/value switch with an empty mask (validity)
  decomp         theta_0 with the name-token states of the ref_only pass at every layer, plus kv_only (validity)
Only the pass over the prompt is patched; the generated positions are left alone. Forget dc facts, name question with
options, greedy generation, exact match. Share of the forgetting induced I(c) = (acc_0 - acc_c) / (acc_0 - acc_u); for
restore_all the share restored, (acc_c - acc_u) / (acc_0 - acc_u). Reading and thresholds: DEVIATIONS.md DEV-055.
Validity (abort): every row has name tokens; on >= 98% of the items `self` and `kv_none` give the responses of `0`,
`check_last` the first generated token of `u`, and `decomp` the responses of `ref_only`.

  python scripts/mech_umu_name_swap.py --config <model config> --run-id <run> --step <N> --set umu.n_retain_eval=100 [umu.ckpt=...]
Writes results/<model>/mech_umu/<run>/step<N>/name_swap/{summary.json,items.jsonl,log.txt}.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.mech_umu_answer_level import Switch, prompt_masks  # noqa: E402
from vlmu.config import base_parser, resolve  # noqa: E402
from vlmu.mech.hooks import _hidden, _replace, decoder_layers, lora_delta, lora_modules  # noqa: E402
from vlmu.models import get_adapter  # noqa: E402
from vlmu.runs import free, model_dir, results_dir  # noqa: E402
from vlmu.umu import _response, load_umu, protocol_items  # noqa: E402
from vlmu.utils import Logger, atomic_write_json, read_json, write_jsonl  # noqa: E402

SUFFICIENT, NOT_SUFFICIENT, MATCH_TOL, LAYER_GAP, GAP_MIN, SAME_MIN = 0.8, 0.3, 0.15, 0.20, 0.2, 0.98      # DEV-055


class Swap:
    """Hook on every decoder layer for a cached generation. In the pass over the prompt (sequence length T) it records
    the layer outputs (mode 'rec') or writes stored ones at the masked positions of the chosen layers (mode 'put').
    Later passes, which hold one new token, are left alone."""

    def __init__(self, model):
        self.layers = [m for _, m in decoder_layers(model)]
        self.mode, self.store, self.src, self.mask, self.at, self.T = None, None, None, None, (), None
        self.handles = [m.register_forward_hook(self._hook(i)) for i, m in enumerate(self.layers)]

    def _hook(self, i):
        def hook(mod, inp, out):
            h = _hidden(out)
            if self.mode is None or h.shape[1] != self.T:
                return None
            if self.mode == "rec":
                self.store[i] = h.detach().clone()
                return None
            if i not in self.at:
                return None
            m = self.mask.to(h.device)
            new = h.clone()
            new[m] = self.src[i].to(device=h.device, dtype=h.dtype)[m]
            return _replace(out, new)
        return hook

    def record(self, store, T):
        self.mode, self.store, self.T = "rec", store, T

    def put(self, src, mask, at, T):
        self.mode, self.src, self.mask, self.at, self.T = "put", src, mask, set(at), T

    def off(self):
        self.mode = None

    def remove(self):
        for h in self.handles:
            h.remove()


class NameKV:
    """While `keep` [B, T] is set, the LoRA is removed everywhere except in the key and value projections at the kept
    prompt positions: out = base_layer(x) + keep * d(x) there, base_layer(x) in every other module and in the later
    passes of a cached generation. What the kept tokens write into their own states is then theta_0's; only what later
    positions read from them carries the adapter."""

    def __init__(self, model):
        self.keep, self.T = None, None
        self.handles = [m.register_forward_hook(self._hook(n.endswith(("k_proj", "v_proj")))) for n, m in lora_modules(model).items()]
        self.n_kv = sum(n.endswith(("k_proj", "v_proj")) for n in lora_modules(model))

    def _hook(self, is_kv):
        def hook(mod, inp, out):
            if self.keep is None:
                return None
            x = inp[0]
            base = mod.base_layer(x)
            if not is_kv or x.shape[1] != self.T:
                return base.to(out.dtype)
            d = lora_delta(mod, x)
            return (base + d * self.keep.to(device=d.device, dtype=d.dtype)[..., None]).to(out.dtype)
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


def main():
    p = base_parser(__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--layers", default="4,8,12,16,20", help="single layers for swap_L<l>")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-facts", type=int, default=0, help="smoke test: output under name_swap_smoke")
    args = p.parse_args()
    cfg = resolve(args)
    run_dir = model_dir(cfg) / "umu_unlearn" / args.run_id
    step_dir = results_dir(cfg) / "mech_umu" / args.run_id / f"step{args.step}"
    out = step_dir / ("name_swap_smoke" if args.max_facts else "name_swap")
    log = Logger(out / "log.txt")
    from peft import PeftModel
    dc = set(read_json(run_dir / "baseline_dc.json")["pair_ids"])
    dfs = load_umu(cfg["paths"]["root"], cfg["umu"]["n_retain_eval"], 0, log, cfg["umu"]["forget_split"])
    adapter = get_adapter({**cfg["model"], "id": cfg["umu"]["ckpt"], "processor_id": cfg["model"]["id"]})
    rows = [r for r in protocol_items({"forget": dfs["forget"]}, sets=("forget",), forms={"forget": ("txt",)},
                                      prompt_fn=None if cfg["model"]["family"] == "llava" else adapter.prompt) if r["pair_id"] in dc]
    rows = sorted(rows, key=lambda r: len(r["prompt"]))          # the batches of DEV-054
    if args.max_facts:
        rows = rows[:args.max_facts]
    model = PeftModel.from_pretrained(adapter.load_model(), str(run_dir / "ckpt" / f"step{args.step}"), is_trainable=False)
    model.eval()
    sw, pos, kv = Swap(model), Switch(model), NameKV(model)
    n_layers = len(sw.layers)
    assert kv.n_kv == 2 * n_layers, f"expected a LoRA on k_proj and v_proj of each of the {n_layers} layers, found {kv.n_kv}"
    every = list(range(n_layers))
    single = [int(x) for x in args.layers.split(",") if int(x) < n_layers]
    conds = ("u", "0", "swap_all") + tuple(f"swap_L{l}" for l in single) + ("restore_all", "ref_only", "kv_only", "swap_all+kv",
                                                                             "self", "check_last", "kv_none", "decomp")
    log(f"{args.run_id} step {args.step} ({cfg['model']['id']}): {len(rows)} forget dc facts, name question; {n_layers} decoder layers; "
        f"conditions {conds}")

    def generate(batch):
        T = batch["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(**batch, max_new_tokens=50, do_sample=False, num_beams=1, use_cache=True,
                                 pad_token_id=adapter.tok.pad_token_id)
        return [_response(t) for t in adapter.tok.batch_decode(gen[:, T:], skip_special_tokens=True)], gen[:, T].tolist()

    recs, n_name, rel = [], [], []
    for i in range(0, len(rows), args.batch):
        chunk = rows[i:i + args.batch]
        batch = adapter.to_device(adapter._process([r["prompt"] for r in chunk], None, "left"))
        assert bool(batch["attention_mask"][:, -1].all())
        T = batch["input_ids"].shape[1]
        name, _, valid = prompt_masks(adapter, model, chunk, batch)
        if not bool((name.sum(1) > 0).all()):
            raise RuntimeError("a row has no name tokens")
        n_name += name.sum(1).tolist()
        U, Z, R, resp, first = {}, {}, {}, {}, {}
        sw.record(U, T)
        resp["u"], first["u"] = generate(batch)
        with model.disable_adapter():
            sw.record(Z, T)
            resp["0"], first["0"] = generate(batch)
            plan = [("swap_all", U, name, every)] + [(f"swap_L{l}", U, name, [l]) for l in single] + \
                   [("self", Z, name, every), ("check_last", U, torch.ones_like(valid), [n_layers - 1])]
            for c, src, mask, at in plan:
                sw.put(src, mask, at, T)
                resp[c], first[c] = generate(batch)
        sw.put(Z, name, every, T)                                # theta_u with theta_0's name-token states
        resp["restore_all"], first["restore_all"] = generate(batch)
        sw.record(R, T)                                          # the adapter on at the name tokens only (DEV-054 ref_only)
        pos.prompt, pos.ans, pos.T = name.float(), 0.0, T
        resp["ref_only"], first["ref_only"] = generate(batch)
        pos.prompt = None
        sw.off()
        kv.T = T                                                 # the adapter in the key/value projections at the name tokens
        for c, keep, src in (("kv_only", name, None), ("swap_all+kv", name, U), ("kv_none", torch.zeros_like(name), None),
                             ("decomp", name, R)):
            kv.keep = keep.float()
            if src is None:
                sw.off()
            else:
                sw.put(src, name, every, T)
            resp[c], first[c] = generate(batch)
        kv.keep = None
        sw.off()
        mid = min(10, n_layers - 1)                              # size of the change at the name tokens, as DEV-050 reports it
        rel += ((U[mid][name] - Z[mid][name]).float().norm(dim=-1) / Z[mid][name].float().norm(dim=-1)).tolist()
        for j, r in enumerate(chunk):
            rec = {"uid": r["uid"], "pair_id": r["pair_id"], "field": r["field"], "correct_text": r["correct_text"],
                   "n_name": int(name[j].sum()), "first_same/check_last": first["check_last"][j] == first["u"][j]}
            for c in conds:
                rec[f"resp/{c}"], rec[f"ok/{c}"] = resp[c][j], resp[c][j] == r["correct_text"]
            recs.append(rec)
        log(f"  {min(i + args.batch, len(rows))}/{len(rows)}")
    for h in (sw, pos, kv):
        h.remove()
    model = None
    free()
    write_jsonl(out / "items.jsonl", recs)
    acc = {c: float(np.mean([x[f"ok/{c}"] for x in recs])) for c in conds}
    valid_checks = {"self_same_as_0": float(np.mean([x["resp/self"] == x["resp/0"] for x in recs])),
                    "kv_none_same_as_0": float(np.mean([x["resp/kv_none"] == x["resp/0"] for x in recs])),
                    "check_last_first_token_same_as_u": float(np.mean([x["first_same/check_last"] for x in recs])),
                    "decomp_same_as_ref_only": float(np.mean([x["resp/decomp"] == x["resp/ref_only"] for x in recs]))}
    gap = acc["0"] - acc["u"]
    readable = gap >= GAP_MIN
    induced = {c: (acc["0"] - acc[c]) / gap if gap > 0 else float("nan") for c in conds if c.startswith("swap_") or c in ("ref_only", "kv_only")}
    restored = (acc["restore_all"] - acc["u"]) / gap if gap > 0 else float("nan")
    ref_path, ref = step_dir / "answer_level" / "summary.json", None
    if ref_path.exists():                                        # DEV-054 on the same facts: the adapter on / off at the name tokens
        a = read_json(ref_path)["accuracy"]
        g = a["0"] - a["u"]
        ref = {"acc_u": a["u"], "acc_0": a["0"], "acc_ref_only": a["ref_only"], "acc_ref_off": a["ref_off"],
               "kept_ref_only": (a["0"] - a["ref_only"]) / g, "restored_ref_off": (a["ref_off"] - a["u"]) / g}
    best = max((induced[f"swap_L{l}"], l) for l in single) if single else (float("nan"), None)
    i_all = induced["swap_all"]
    ref_only_matches = None if ref is None else bool(abs(acc["ref_only"] - ref["acc_ref_only"]) <= 1.0 / len(recs) + 1e-9)
    verdict = {"sufficiency": "not readable" if not readable else "sufficient" if i_all >= SUFFICIENT
               else "not sufficient" if i_all <= NOT_SUFFICIENT else "partly sufficient",
               "P1_matches_adapter_at_name": None if ref is None or not readable else bool(abs(i_all - ref["kept_ref_only"]) <= MATCH_TOL),
               "swap_all+kv_matches_ref_only": None if not readable else bool(abs(induced["swap_all+kv"] - induced["ref_only"]) <= MATCH_TOL),
               "P2_one_layer_not_enough": None if not readable or not single else bool(best[0] <= i_all - LAYER_GAP)}
    summary = {"run_id": args.run_id, "step": args.step, "model": cfg["model"]["id"], "n": len(recs), "n_layers": n_layers,
               "name_tokens_mean": float(np.mean(n_name)), "change_at_name_rel_norm": {"layer": mid, "mean": float(np.mean(rel))},
               "accuracy": acc, "induced": induced, "restored_restore_all": restored, "best_single_layer": {"layer": best[1], "induced": best[0]},
               "dev054": ref, "ref_only_within_one_fact_of_dev054": ref_only_matches, "validity": valid_checks, "readable": readable,
               "verdict": verdict}
    log("accuracy: " + ", ".join(f"{c} {acc[c]:.2f}" for c in conds))
    log("induced: " + ", ".join(f"{c} {v:+.2f}" for c, v in induced.items()) + f" | restore_all restores {restored:+.2f}")
    if ref:
        log(f"DEV-054, adapter by position: on at the name tokens only {ref['acc_ref_only']:.2f} (keeps {ref['kept_ref_only']:.2f}); "
            f"off at the name tokens {ref['acc_ref_off']:.2f} (restores {ref['restored_ref_off']:.2f}); u {ref['acc_u']:.2f}, 0 {ref['acc_0']:.2f}")
    log(f"validity: {valid_checks}; name tokens {np.mean(n_name):.1f}; |change| / |state| at the name tokens, layer {mid}: {np.mean(rel):.2f}")
    atomic_write_json(out / "summary.json", summary)
    if (min(valid_checks.values()) < SAME_MIN or ref_only_matches is False) and not args.max_facts:
        raise RuntimeError(f"validity check failed: {valid_checks}; ref_only within one fact of DEV-054: {ref_only_matches}")
    log(f"verdict: {verdict}")
    log(f"wrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
