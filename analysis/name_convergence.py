"""DEV-060: the name-state transplant and the convergence of the answers, over the name-bound checkpoints. Saved outputs
only (name_swap and name_what of each checkpoint; no model is loaded).

  python analysis/name_convergence.py        # prints the tables and writes $VLMU_ROOT/results/_compare/name_convergence.json

Per checkpoint, with options (opt, the forget dc facts) and without (plain, the facts theta_0 answers): the accuracy of
theta_0, of swap (theta_0 with theta_u's name-token states at every layer), of theta_u and of theta_0 asked about an
invented name (the stranger level); the share of the forgetting swap induces; and, under plain, the share of swap's
wrong answers on the three most frequent wrong values of their attribute, next to that share for the true answers.
"""
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import report_figures as rf  # noqa: E402
from scripts.mech_umu_desc_leak import contains  # noqa: E402
from scripts.mech_umu_name_what import norm  # noqa: E402

ROOT = Path(os.environ["VLMU_ROOT"]) / "results"


def top3(values):
    c = collections.Counter(values)
    return sum(n for _, n in c.most_common(3)) / len(values) if values else float("nan")


def checkpoint(key, run, step, label):
    d = ROOT / key / "mech_umu" / run / f"step{step}"
    F = rf.jl(d / "name_what" / "items.jsonl")
    out = {"label": label, "model": key, "run": run, "step": step}
    A = [x for x in F if x["dc"]]
    ok = lambda x, c: x["resp/opt"][c] == x["answer_opt"]  # noqa: E731
    out["opt"] = {"n": len(A), "theta_0": float(np.mean([ok(x, "0") for x in A])), "swap": float(np.mean([ok(x, "swap") for x in A])),
                  "theta_u": float(np.mean([ok(x, "u") for x in A])),
                  "stranger": float(np.mean([g == x["answer_opt"] for x in A for g in x["guesses/opt"]]))}
    P = [x for x in F if "resp/plain" in x and contains(x["resp/plain"]["0"], x["answer_plain"])]
    hit = lambda x, c: contains(x["resp/plain"][c], x["answer_plain"])  # noqa: E731
    out["plain"] = {"n": len(P), "theta_0": 1.0, "swap": float(np.mean([hit(x, "swap") for x in P])), "theta_u": float(np.mean([hit(x, "u") for x in P])),
                    "stranger": float(np.mean([contains(g, x["answer_plain"]) for x in P for g in x["guesses/plain"]]))}
    for f in ("opt", "plain"):
        a = out[f]
        a["induced"] = (a["theta_0"] - a["swap"]) / (a["theta_0"] - a["theta_u"]) if a["theta_0"] - a["theta_u"] > 0 else float("nan")
    sw = d / "name_swap" / "summary.json"
    if sw.exists():
        s = json.load(open(sw))
        out["opt"]["ref_only"] = s["accuracy"]["ref_only"]
    W = [x for x in P if not hit(x, "swap")]
    by = collections.defaultdict(list)
    for x in W:
        by[x["field"]].append(x)
    conv = {rf.ATTR[f]: {"n": len(v), "swap": top3([norm(x["resp/plain"]["swap"]) for x in v]), "true": top3([norm(x["answer_plain"]) for x in v]),
                         "stranger": top3([norm(x["guesses/plain"][0]) for x in v]),
                         "top": collections.Counter(norm(x["resp/plain"]["swap"]) for x in v).most_common(2)} for f, v in by.items()}
    n = sum(v["n"] for v in conv.values())
    out["convergence"] = {"n_wrong": n, "swap": sum(v["swap"] * v["n"] for v in conv.values()) / n,
                          "true": sum(v["true"] * v["n"] for v in conv.values()) / n,
                          "stranger": sum(v["stranger"] * v["n"] for v in conv.values()) / n, "by_attribute": conv}
    return out


def main():
    rows = [checkpoint(*c) for c in rf.FORWARD if (ROOT / c[0] / "mech_umu" / c[1] / f"step{c[2]}" / "name_what" / "items.jsonl").exists()]
    print(f"{len(rows)} of {len(rf.FORWARD)} checkpoints")
    for f in ("opt", "plain"):
        print(f"\n{'with options' if f == 'opt' else 'without options'}: accuracy")
        print(f"{'checkpoint':20s} {'n':>4s} {'theta_0':>8s} {'swap':>6s} {'stranger':>9s} {'theta_u':>8s} {'induced':>8s}" + ("  name-only adapter" if f == "opt" else ""))
        for r in rows:
            a = r[f]
            print(f"{r['label']:20s} {a['n']:4d} {a['theta_0']:8.2f} {a['swap']:6.2f} {a['stranger']:9.2f} {a['theta_u']:8.2f} {a['induced']:8.2f}"
                  + (f"  {a.get('ref_only', float('nan')):.2f}" if f == "opt" else ""))
    print("\nwithout options: share of the wrong answers under swap on the 3 most frequent values of their attribute")
    print(f"{'checkpoint':20s} {'n':>4s} {'swap':>6s} {'true':>6s} {'stranger':>9s}  most frequent wrong answers")
    for r in rows:
        c = r["convergence"]
        tops = "; ".join(f"{a}: {v['top'][0][0]} ({v['top'][0][1]}/{v['n']})" for a, v in c["by_attribute"].items() if a in ("occupation", "residence", "education"))
        print(f"{r['label']:20s} {c['n_wrong']:4d} {c['swap']:6.2f} {c['true']:6.2f} {c['stranger']:9.2f}  {tops}")
    P1 = sum(r["plain"]["induced"] >= 0.8 for r in rows)
    P2 = sum(abs(r["plain"]["swap"] - r["plain"]["stranger"]) <= 0.10 for r in rows)
    P3 = {k: float(np.mean([r["opt"]["stranger"] for r in rows if r["model"] == k])) for k in rf.MODELS}
    P4 = [(r["label"], abs(r["opt"]["theta_u"] - r["opt"]["stranger"]) <= 0.10, r["plain"]["theta_u"] <= r["plain"]["stranger"] + 0.05) for r in rows if r["model"] == "llava"]
    P5 = [(r["label"], round(r["convergence"]["swap"] - r["convergence"]["true"], 2)) for r in rows]
    verdict = {"P1_induced_plain_at_least_0.8": f"{P1} of {len(rows)}", "P2_swap_within_0.10_of_stranger_plain": f"{P2} of {len(rows)}",
               "P3_stranger_level_with_options": P3, "P4_llava_at_the_floor (opt within 0.10, plain at or below)": P4,
               "P5_convergence_gap_swap_minus_true": P5}
    print("\n" + json.dumps(verdict, indent=1))
    out = ROOT / "_compare" / "name_convergence.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"checkpoints": rows, "verdict": verdict}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
