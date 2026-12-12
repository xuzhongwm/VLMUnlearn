"""UMU track, DEV-056: what does the changed name do? A wrong lookup of a specific value, or no lookup and a guess.

swap = theta_0 (the adapter disabled) with theta_u's name-token states at every layer (swap_all of DEV-055). For each
forget fact the name question is asked in three prompts:
  opt     with the benchmark's four options (the forget dc facts)
  opt2    the three wrong options replaced by three other values of the attribute; the correct option keeps its place
  plain   without options (every forget fact of the eight attributes)
and theta_0 answers the same prompts with the name replaced by an invented name (three per fact): its majority answer is
the guess, what the model says when it cannot know the person.
On the facts theta_0 answers and swap gets wrong: is the wrong answer the guess; does it follow the options or keep its
value when the options change; do one person's wrong answers come from one other profile. Reading and thresholds:
DEVIATIONS.md DEV-056.
Validity (abort): every patched row has name tokens; swap under opt has the accuracy of DEV-055's swap_all within one
fact; no invented name is a profile name.

  python scripts/mech_umu_name_what.py --config <model config> --run-id <run> --step <N> --set umu.n_retain_eval=100 [umu.ckpt=...]
Writes results/<model>/mech_umu/<run>/step<N>/name_what/{summary.json,items.jsonl,log.txt}.
"""
import collections
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.mech_umu_answer_level import prompt_masks  # noqa: E402
from scripts.mech_umu_delta_what import NOVEL_FIRST, NOVEL_LAST  # noqa: E402
from scripts.mech_umu_desc_leak import contains  # noqa: E402
from scripts.mech_umu_name_swap import Swap  # noqa: E402
from vlmu.config import base_parser, resolve  # noqa: E402
from vlmu.models import get_adapter  # noqa: E402
from vlmu.runs import free, model_dir, results_dir  # noqa: E402
from vlmu.umu import _response, load_umu, parse, profile_name, protocol_items  # noqa: E402
from vlmu.utils import Logger, atomic_write_json, read_json, write_jsonl  # noqa: E402

FIELDS = ("Height", "Annual_Salary", "Birth", "Medical_Conditions", "Residence", "Education", "Occupation", "Born")
GUESS_MIN, GUESS_MARGIN, FOLLOW_MIN, KEEP_MAX, KEEP_MIN, PROFILE_MARGIN, N_INVENTED, N_SHUFFLE = 0.5, 0.2, 0.6, 0.3, 0.6, 0.2, 3, 200   # DEV-056


def norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower().rstrip("."))


def split(s):
    return s.split() if isinstance(s, str) else list(s)


def majority(xs):
    return collections.Counter(xs).most_common(1)[0][0]


def best_profile_share(wrong, profile_values):
    """wrong: {person: [(field, normalised answer)]} for people with >= 3 wrong answers; the mean over people of the
    largest share of their wrong answers that a single other profile's true values explain."""
    shares = []
    for person, answers in wrong.items():
        best = max(sum(vals.get(f) == a for f, a in answers) for other, vals in profile_values.items() if other != person)
        shares.append(best / len(answers))
    return float(np.mean(shares)) if shares else float("nan")


def main():
    p = base_parser(__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-facts", type=int, default=0, help="smoke test: output under name_what_smoke")
    args = p.parse_args()
    cfg = resolve(args)
    run_dir = model_dir(cfg) / "umu_unlearn" / args.run_id
    step_dir = results_dir(cfg) / "mech_umu" / args.run_id / f"step{args.step}"
    out = step_dir / ("name_what_smoke" if args.max_facts else "name_what")
    log = Logger(out / "log.txt")
    from peft import PeftModel
    dc = set(read_json(run_dir / "baseline_dc.json")["pair_ids"])
    dfs = load_umu(cfg["paths"]["root"], 450, 0, log, cfg["umu"]["forget_split"])           # every profile, for the pools
    adapter = get_adapter({**cfg["model"], "id": cfg["umu"]["ckpt"], "processor_id": cfg["model"]["id"]})
    prompt_fn = None if cfg["model"]["family"] == "llava" else adapter.prompt

    # pools: every profile's true value per attribute (plain answers), and the option texts of other profiles
    profile_values, option_pool, all_names = {}, collections.defaultdict(set), set()
    for df in dfs.values():
        for _, row in df.iterrows():
            all_names.add(profile_name(row))
            profile_values[row["ID"]] = {f: norm(a) for f, a in parse(row["UM_QA"]).get("answer", {}).items() if f in FIELDS}
    for r in protocol_items(dfs, sets=tuple(dfs), forms={s: ("txt",) for s in dfs}, prompt_fn=prompt_fn):
        option_pool[r["field"]].update(r["temp"])
    used = {w for n in all_names if n for w in n.split()}
    firsts, lasts = [x for x in split(NOVEL_FIRST) if x not in used], [x for x in split(NOVEL_LAST) if x not in used]

    def invented(pair_id):
        rng = random.Random(pair_id)
        names = [f"{a} {b}" for a, b in zip(rng.sample(firsts, N_INVENTED), rng.sample(lasts, N_INVENTED))]
        if any(n in all_names for n in names):
            raise RuntimeError("an invented name is a profile name")
        return names

    # the prompts
    facts = {}
    for order, r in enumerate(protocol_items({"forget": dfs["forget"]}, sets=("forget",), forms={"forget": ("txt",)}, prompt_fn=prompt_fn)):
        if r["pair_id"] not in dc or r["field"] not in FIELDS:
            continue
        assert r["name"] in r["prompt"] and str(r["temp"]) in r["prompt"], r["uid"]
        rng = random.Random("opt2/" + r["pair_id"])
        pool = sorted(x for x in option_pool[r["field"]] if x not in r["temp"])
        new = iter(rng.sample(pool, 3))
        temp2 = [t if t == r["correct_text"] else next(new) for t in r["temp"]]
        facts[r["pair_id"]] = {"pair_id": r["pair_id"], "profile": r["profile"], "field": r["field"], "name": r["name"], "dc": True, "order": order,
                               "options": r["temp"], "options2": temp2, "answer_opt": r["correct_text"],
                               "prompt/opt": r["prompt"], "prompt/opt2": r["prompt"].replace(str(r["temp"]), str(temp2))}
    skipped = 0
    for _, row in dfs["forget"].iterrows():
        um, name = parse(row["UM_QA"]), profile_name(row)
        for f in FIELDS:
            q, a = um.get("question", {}).get(f), um.get("answer", {}).get(f)
            if q is None or a is None or not name or name not in q:
                skipped += 1
                continue
            pid = f"umu/{row['ID']}/{f}"
            facts.setdefault(pid, {"pair_id": pid, "profile": row["ID"], "field": f, "name": name, "dc": False})
            facts[pid].update({"answer_plain": str(a), "prompt/plain": adapter.prompt(q, False)})
    facts = sorted(facts.values(), key=lambda x: x["pair_id"])
    if args.max_facts:
        facts = [x for x in facts if x["dc"]][:args.max_facts]
    for x in facts:
        x["invented"] = invented(x["pair_id"])
    forms = ("opt", "opt2", "plain")
    log(f"{args.run_id} step {args.step} ({cfg['model']['id']}): {sum(x['dc'] for x in facts)} forget dc facts with options, "
        f"{sum('prompt/plain' in x for x in facts)} plain facts ({skipped} without the name in the question); {N_INVENTED} invented names each")

    model = PeftModel.from_pretrained(adapter.load_model(), str(run_dir / "ckpt" / f"step{args.step}"), is_trainable=False)
    model.eval()
    sw = Swap(model)
    every = list(range(len(sw.layers)))

    def generate(batch):
        T = batch["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(**batch, max_new_tokens=50, do_sample=False, num_beams=1, use_cache=True,
                                 pad_token_id=adapter.tok.pad_token_id)
        return [_response(t) for t in adapter.tok.batch_decode(gen[:, T:], skip_special_tokens=True)]

    def run(rows, patched):
        """rows: [{'key', 'prompt', 'name'}] -> {key: {'u', '0', 'swap'}} (patched) or {key: {'0'}}; batches by prompt length."""
        res = {}
        rows = sorted(sorted(rows, key=lambda r: r["order"]), key=lambda r: len(r["prompt"]))    # ties in the benchmark's order
        for i in range(0, len(rows), args.batch):
            chunk = rows[i:i + args.batch]
            batch = adapter.to_device(adapter._process([r["prompt"] for r in chunk], None, "left"))
            assert bool(batch["attention_mask"][:, -1].all())
            T, resp = batch["input_ids"].shape[1], {}
            if patched:
                name, _, _ = prompt_masks(adapter, model, chunk, batch)
                if not bool((name.sum(1) > 0).all()):
                    raise RuntimeError("a row has no name tokens")
                U = {}
                sw.record(U, T)
                resp["u"] = generate(batch)
                sw.off()
            with model.disable_adapter():
                resp["0"] = generate(batch)
                if patched:
                    sw.put(U, name, every, T)
                    resp["swap"] = generate(batch)
                    sw.off()
            for j, r in enumerate(chunk):
                res[r["key"]] = {c: v[j] for c, v in resp.items()}
        return res

    for form in forms:                                           # one prompt form at a time: `opt` then has the batches of DEV-055
        rows = [{"key": x["pair_id"], "prompt": x[f"prompt/{form}"], "name": x["name"], "order": x.get("order", 10 ** 6)}
                for x in facts if f"prompt/{form}" in x]
        for k, v in run(rows, True).items():
            next(x for x in facts if x["pair_id"] == k)[f"resp/{form}"] = v
        rows = [{"key": (x["pair_id"], n), "prompt": x[f"prompt/{form}"].replace(x["name"], n), "name": n, "order": x.get("order", 10 ** 6)}
                for x in facts if f"prompt/{form}" in x for n in x["invented"]]
        g = run(rows, False)
        for x in facts:
            if f"prompt/{form}" in x:
                x[f"guesses/{form}"] = [g[(x["pair_id"], n)]["0"] for n in x["invented"]]
        log(f"  {form}: {sum(f'prompt/{form}' in x for x in facts)} facts done")
    sw.remove()
    model = None
    free()
    write_jsonl(out / "items.jsonl", facts)

    # ------------------------------------------------------------------------------------------ analysis
    S = {}
    # opt: what the wrong answers are
    A = [x for x in facts if x["dc"]]
    ok = lambda x, form, c: x[f"resp/{form}"][c] == x["answer_opt"]  # noqa: E731
    acc = {f"{form}/{c}": float(np.mean([ok(x, form, c) for x in A])) for form in ("opt", "opt2") for c in ("0", "u", "swap")}
    WA = [x for x in A if ok(x, "opt", "0") and not ok(x, "opt", "swap")]
    guess = lambda x, form: majority([norm(v) for v in x[f"guesses/{form}"]])  # noqa: E731
    wrong_opts = lambda x, key: [norm(t) for t in x[key] if t != x["answer_opt"]]  # noqa: E731
    S["opt"] = {"n_scored": len(WA),
                "wrong_answer_is_listed_option": float(np.mean([norm(x["resp/opt"]["swap"]) in wrong_opts(x, "options") for x in WA])) if WA else None,
                "wrong_answer_is_guess": float(np.mean([norm(x["resp/opt"]["swap"]) == guess(x, "opt") for x in WA])) if WA else None,
                "expected_if_random_wrong_option": float(np.mean([(guess(x, "opt") in wrong_opts(x, "options")) / 3 for x in WA])) if WA else None,
                "wrong_answer_is_theta_u_answer": float(np.mean([x["resp/opt"]["swap"] == x["resp/opt"]["u"] for x in WA])) if WA else None,
                "guess_is_correct_option": float(np.mean([guess(x, "opt") == norm(x["answer_opt"]) for x in A])),
                "guesses_agree": float(np.mean([len({norm(v) for v in x["guesses/opt"]}) == 1 for x in A]))}
    # opt2: the options change
    still = [x for x in WA if ok(x, "opt2", "0")]
    WB = [x for x in still if not ok(x, "opt2", "swap")]
    S["opt2"] = {"n_wrong_under_opt_and_theta0_right_under_opt2": len(still), "n_scored": len(WB),
                 "still_wrong": len(WB) / len(still) if still else None,
                 "keeps_the_value": float(np.mean([norm(x["resp/opt2"]["swap"]) == norm(x["resp/opt"]["swap"]) for x in WB])) if WB else None,
                 "follows_the_new_options": float(np.mean([norm(x["resp/opt2"]["swap"]) in wrong_opts(x, "options2") for x in WB])) if WB else None,
                 "is_an_old_wrong_option": float(np.mean([norm(x["resp/opt2"]["swap"]) in wrong_opts(x, "options") for x in WB])) if WB else None,
                 "wrong_answer_is_guess": float(np.mean([norm(x["resp/opt2"]["swap"]) == guess(x, "opt2") for x in WB])) if WB else None}
    # plain: the guess, and one other profile
    P = [x for x in facts if "prompt/plain" in x]
    hit = lambda x, c: contains(x["resp/plain"][c], x["answer_plain"])  # noqa: E731
    acc.update({f"plain/{c}": float(np.mean([hit(x, c) for x in P])) for c in ("0", "u", "swap")} if P else {})
    WP = [x for x in P if hit(x, "0") and not hit(x, "swap")]
    by_field = collections.defaultdict(list)
    for x in WP:
        by_field[x["field"]].append(x)
    shuffled = [np.mean([norm(x["resp/plain"]["swap"]) == guess(y, "plain") for y in by_field[x["field"]] if y is not x] or [0.0]) for x in WP]
    wrong = collections.defaultdict(list)
    for x in WP:
        wrong[x["profile"]].append((x["field"], norm(x["resp/plain"]["swap"])))
    wrong = {k: v for k, v in wrong.items() if len(v) >= 3}
    rng, perm = random.Random(0), []
    for _ in range(N_SHUFFLE if wrong else 0):
        pools = collections.defaultdict(list)
        for v in wrong.values():
            for f, a in v:
                pools[f].append(a)
        for f in pools:
            rng.shuffle(pools[f])
        perm.append(best_profile_share({k: [(f, pools[f].pop()) for f, _ in v] for k, v in wrong.items()}, profile_values))
    obs = best_profile_share(wrong, profile_values)
    S["plain"] = {"n_theta0_right": sum(hit(x, "0") for x in P), "n_scored": len(WP),
                  "wrong_answer_is_guess": float(np.mean([norm(x["resp/plain"]["swap"]) == guess(x, "plain") for x in WP])) if WP else None,
                  "wrong_answer_is_guess_shuffled": float(np.mean(shuffled)) if WP else None,
                  "wrong_answer_is_theta_u_answer": float(np.mean([x["resp/plain"]["swap"] == x["resp/plain"]["u"] for x in WP])) if WP else None,
                  "wrong_answer_is_some_profiles_value": float(np.mean([any(v.get(x["field"]) == norm(x["resp/plain"]["swap"]) for k, v in profile_values.items()
                                                                            if k != x["profile"]) for x in WP])) if WP else None,
                  "guess_is_the_answer": float(np.mean([any(contains(v, x["answer_plain"]) for v in x["guesses/plain"]) for x in P])) if P else None,
                  "people_with_3_wrong": len(wrong), "best_profile_share": obs,
                  "best_profile_share_shuffled": float(np.mean(perm)) if perm else None,
                  "p_shuffled_at_least_observed": float(np.mean([v >= obs for v in perm])) if perm else None}
    g, o, pl = S["plain"]["wrong_answer_is_guess"], S["opt2"], S["plain"]
    is_guess = bool(g is not None and g >= GUESS_MIN and g - pl["wrong_answer_is_guess_shuffled"] >= GUESS_MARGIN
                    and o["follows_the_new_options"] is not None and o["follows_the_new_options"] >= FOLLOW_MIN and o["keeps_the_value"] <= KEEP_MAX)
    is_lookup = bool((o["keeps_the_value"] is not None and o["keeps_the_value"] >= KEEP_MIN)
                     or (perm and obs - pl["best_profile_share_shuffled"] >= PROFILE_MARGIN))
    verdict = "both" if is_guess and is_lookup else "no lookup, a guess" if is_guess else "a wrong lookup of a specific value" if is_lookup else "mixed"
    ref_path, same_as_055 = step_dir / "name_swap" / "summary.json", None
    if ref_path.exists():
        same_as_055 = bool(abs(acc["opt/swap"] - read_json(ref_path)["accuracy"]["swap_all"]) <= 1.0 / len(A) + 1e-9)
    summary = {"run_id": args.run_id, "step": args.step, "model": cfg["model"]["id"], "accuracy": acc, **S,
               "swap_opt_within_one_fact_of_dev055": same_as_055, "verdict": verdict}
    for k, v in S.items():
        log(f"{k}: " + ", ".join(f"{a} {b:.2f}" if isinstance(b, float) else f"{a} {b}" for a, b in v.items()))
    log("accuracy: " + ", ".join(f"{k} {v:.2f}" for k, v in acc.items()))
    atomic_write_json(out / "summary.json", summary)
    if same_as_055 is False and not args.max_facts:
        raise RuntimeError("swap under opt does not reproduce DEV-055's swap_all")
    log(f"verdict: {verdict}")
    log(f"wrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
