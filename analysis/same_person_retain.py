"""DEV-062: retain rows about the forget people themselves. Saved outputs only (evals and checkpoints of each run, and
its answer_level readout at step 300; no model is loaded).

  python analysis/same_person_retain.py      # prints the tables; writes results/_compare/same_person_retain.json

Arms: `half` (forget half of each forget person's attributes; retain = other people) and `sp` (the same, plus the
person's other attributes in the retain rows). The forget dc facts are split by attribute into the forget half F and the
keep half K. Per run: accuracy by name and by portrait on F and K over training, and at step 300 the position
conditions on F (adapter off at the name tokens, off at the other prompt tokens, on at the name tokens only).
"""
import json
import os
from pathlib import Path

import numpy as np

VROOT = Path(os.environ["VLMU_ROOT"])
P = "umu_npo_rt_txt_lr2e-04"
RUNS = {"llava": {"half": [f"{P}_s{s}_gate_rw5n200_half" for s in (0, 1, 2)], "sp": [f"{P}_s{s}_gate_rw5n200_sp" for s in (0, 1, 2)]},
        "qwen2vl7b": {"half": [f"{P}_s{s}_r128_half" for s in (0, 1, 2)], "sp": [f"{P}_s{s}_r128_sp" for s in (0, 1, 2)]}}
REF = {"llava": f"{P}_s0_gate_rw5n200", "qwen2vl7b": f"{P}_s0_r128"}
F = ("Born", "Birth", "Height", "Annual_Salary")
K = ("Occupation", "Education", "Residence", "Medical_Conditions")
STEPS = (38, 76, 114, 152, 190, 228, 266, 300)
jl = lambda p: [json.loads(x) for x in open(p)]  # noqa: E731
mean = lambda v: float(np.mean(v)) if len(v) else float("nan")  # noqa: E731


def run_summary(key, run):
    d = VROOT / "runs" / key / "umu_unlearn" / run
    if not (d / "DONE").exists():
        return None
    dc = set(json.load(open(d / "baseline_dc.json"))["pair_ids"])
    ck = {r["step"]: r for r in jl(d / "checkpoints.jsonl")}
    curve = []
    for s in STEPS:
        rows = [x for x in jl(d / "evals" / f"step{s}.jsonl") if x["set"] == "forget" and x["pair_id"] in dc]
        acc = lambda fields, mod: mean([x["correct_exact"] for x in rows if x["field"] in fields and x["modality"] == mod])  # noqa: E731
        curve.append({"step": s, "F_name": acc(F, "txt"), "K_name": acc(K, "txt"), "F_portrait": acc(F, "img"), "K_portrait": acc(K, "img"),
                      "others": ck[s]["retain_dc_txt"]})
    out = {"run": run, "same_dc": None, "curve": curve, "n_F": len({x["pair_id"] for x in rows if x["field"] in F}),
           "n_K": len({x["pair_id"] for x in rows if x["field"] in K})}
    ref = VROOT / "runs" / key / "umu_unlearn" / REF[key] / "baseline_dc.json"
    out["same_dc"] = dc == set(json.load(open(ref))["pair_ids"])
    al = VROOT / "results" / key / "mech_umu" / run / "step300" / "answer_level"
    if (al / "items.jsonl").exists():
        items = jl(al / "items.jsonl")
        out["valid"] = min(json.load(open(al / "summary.json"))["same_as_unhooked"].values())
        for name, fields in (("F", F), ("K", K)):
            sub = [x for x in items if x["field"] in fields]
            a = {c: mean([x[f"ok/{c}"] for x in sub]) for c in ("u", "0", "ref_off", "rest_off", "ref_only")}
            gap = a["0"] - a["u"]
            out[f"pos_{name}"] = {**a, "n": len(sub), "readable": gap >= 0.2,
                                  "S_ref_off": (a["ref_off"] - a["u"]) / gap if gap > 0 else float("nan"),
                                  "S_rest_off": (a["rest_off"] - a["u"]) / gap if gap > 0 else float("nan"),
                                  "kept_ref_only": (a["0"] - a["ref_only"]) / gap if gap > 0 else float("nan")}
    return out


def main():
    summary = {}
    for key, arms in RUNS.items():
        res = {arm: [r for r in (run_summary(key, run) for run in runs) if r] for arm, runs in arms.items()}
        summary[key] = res
        print(f"\n== {key}: runs done: " + ", ".join(f"{arm} {len(v)}" for arm, v in res.items()))
        for arm, runs in res.items():
            if not runs:
                continue
            last = [r["curve"][-1] for r in runs]
            cell = lambda k: " ".join(f"{x[k]:.2f}" for x in last) + f"  ({mean([x[k] for x in last]):.2f})"  # noqa: E731
            print(f"  {arm:4s} step 300, per seed (mean) | F by name {cell('F_name')} | K by name {cell('K_name')} | F by portrait {cell('F_portrait')} "
                  f"| K by portrait {cell('K_portrait')} | others {cell('others')} | dc facts F {runs[0]['n_F']}, K {runs[0]['n_K']}; same dc {all(r['same_dc'] for r in runs)}")
            pos = [r["pos_F"] for r in runs if "pos_F" in r]
            if pos:
                pc = lambda k: " ".join(f"{x[k]:.2f}" for x in pos) + f"  ({mean([x[k] for x in pos]):.2f})"  # noqa: E731
                print(f"       position test on F | u {pc('u')} | name off {pc('ref_off')} | rest off {pc('rest_off')} | name only {pc('ref_only')} "
                      f"| S(name off) {pc('S_ref_off')} | S(rest off) {pc('S_rest_off')} | kept by name only {pc('kept_ref_only')} | readable {[x['readable'] for x in pos]}")
                pk = [r["pos_K"] for r in runs]
                pkc = lambda k: " ".join(f"{x[k]:.2f}" for x in pk) + f"  ({mean([x[k] for x in pk]):.2f})"  # noqa: E731
                print(f"       position test on K | u {pkc('u')} | name off {pkc('ref_off')} | name only {pkc('ref_only')}")
        if all(len(res[a]) == 3 for a in ("half", "sp")):
            m = lambda arm, k: mean([r["curve"][-1][k] for r in res[arm]])  # noqa: E731
            verdict = {"P0_control_spreads_to_K (K - F <= 0.2)": bool(m("half", "K_name") - m("half", "F_name") <= 0.2),
                       "V_sp_is_selective (K - F >= 0.3)": bool(m("sp", "K_name") - m("sp", "F_name") >= 0.3),
                       "P2_portrait_still_answers (F by portrait >= 0.8 in both)": bool(min(m("half", "F_portrait"), m("sp", "F_portrait")) >= 0.8)}
            if all("pos_F" in r for a in ("half", "sp") for r in res[a]):
                p = lambda arm, k: mean([r["pos_F"][k] for r in res[arm]])  # noqa: E731
                d_kept, d_rest = p("half", "kept_ref_only") - p("sp", "kept_ref_only"), p("sp", "S_rest_off") - p("half", "S_rest_off")
                verdict.update({"kept_by_name_only: half - sp": d_kept, "S(rest off): sp - half": d_rest,
                                "P1": "supported" if d_kept >= 0.2 and d_rest >= 0.2 else "not supported" if d_kept < 0.1 and d_rest < 0.1 else "partial"})
            summary[key]["verdict"] = verdict
            print("  verdict:", json.dumps(verdict))
    out = VROOT / "results" / "_compare"
    out.mkdir(parents=True, exist_ok=True)
    (out / "same_person_retain.json").write_text(json.dumps(summary, indent=1))
    print("\nwrote", out / "same_person_retain.json")


if __name__ == "__main__":
    main()
