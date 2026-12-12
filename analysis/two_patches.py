"""DEV-063: after unlearning with names and portraits together, where is the forgetting of each question form? Saved
outputs only (answer_level_txt, answer_level_img and joint_prompt of each jointly unlearned checkpoint).

  python analysis/two_patches.py      # prints the tables; writes results/_compare/two_patches.json and proposal/figures/two_patches.png

Per checkpoint: accuracy on the forget dc facts for the name question (referent = name tokens), the portrait question
(referent = image tokens) and the name question asked with the portrait (both referents), with the adapter switched by
token position. S(c) = (acc_c - acc_u) / (acc_0 - acc_u). The single-form runs of DEV-054 are printed for comparison.
"""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VROOT = Path(os.environ["VLMU_ROOT"])
MIX = [("llava", "umu_npo_rt_mix_lr2e-04_s0_gate_rw5n200", 540), ("llava", "umu_npo_rt_mix_lr4e-04_s0_gate_rw5n200", 476),
       ("qwen2vl7b", "umu_npo_rt_mix_lr2e-04_s0_r128", 540)]
SINGLE = [("llava", "umu_npo_rt_txt_lr2e-04_s0_gate_rw5n200", 300, "txt"), ("llava", "umu_npo_rt_img_lr4e-04_s2_gate_rw5n200", 210, "img"),
          ("qwen2vl7b", "umu_npo_rt_txt_lr2e-04_s0_r128", 300, "txt"), ("qwen2vl7b", "umu_npo_rt_img_lr4e-04_s0_r128", 180, "img")]
REF_MIN, REST_MAX, REF_LOW, GAP_MIN = 0.7, 0.3, 0.3, 0.2                                    # DEV-063
TITLE = {"umu_npo_rt_mix_lr2e-04_s0_gate_rw5n200": "LLaVA-1.5-7B, lr 2e-4", "umu_npo_rt_mix_lr4e-04_s0_gate_rw5n200": "LLaVA-1.5-7B, lr 4e-4",
         "umu_npo_rt_mix_lr2e-04_s0_r128": "Qwen2-VL-7B, lr 2e-4"}
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
REF_C, ONE_C, OFF_C, REST_C = "#c3c2b7", "#3987e5", "#0d366b", "#9ec5f4"                    # references grey; adapter-off conditions one blue hue
PANELS = [("name question", "Name question", [("u", "unlearned", REF_C), ("ref_off", "adapter off at the name", OFF_C),
                                              ("rest_off", "adapter off elsewhere", REST_C), ("0", "original", REF_C)]),
          ("portrait question", "Portrait question", [("u", "unlearned", REF_C), ("ref_off", "adapter off at the image", OFF_C),
                                                      ("rest_off", "adapter off elsewhere", REST_C), ("0", "original", REF_C)]),
          ("name + portrait", "Name question with the portrait", [("u", "unlearned", REF_C), ("name_off", "adapter off at the name", ONE_C),
                                                                   ("image_off", "adapter off at the image", ONE_C),
                                                                   ("both_off", "adapter off at both", OFF_C), ("0", "original", REF_C)])]


def figure(recs, path):
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK2,
                         "axes.titlesize": 9, "axes.titleweight": "semibold"})
    fig, axes = plt.subplots(len(recs), 3, figsize=(10.4, 1.9 * len(recs) + 0.5), sharex=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for r, rec in enumerate(recs):
        for c, (key, title, bars) in enumerate(PANELS):
            ax = axes[r][c]
            ax.set_facecolor(SURFACE)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.grid(axis="x", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            acc = rec[key]["accuracy"]
            ys = list(range(len(bars)))[::-1]
            ax.barh(ys, [acc[k] for k, _, _ in bars], color=[col for _, _, col in bars], height=0.62)
            for y, (k, _, _) in zip(ys, bars):
                ax.text(acc[k] + 0.02, y, f"{acc[k]:.2f}", va="center", ha="left", color=INK, fontsize=8)
            ax.set_yticks(ys, [lab for _, lab, _ in bars])
            ax.tick_params(axis="y", length=0)
            ax.set_xlim(0, 1.12)
            ax.set_xticks([0, 0.5, 1.0])
            if r == 0:
                ax.set_title(title, loc="left", color=INK, pad=30)
            if c == 0:
                ax.text(-0.62, 1.1, TITLE.get(rec["run"], rec["run"]), transform=ax.transAxes, color=INK2, fontsize=9, ha="left")
            if r == len(recs) - 1:
                ax.set_xlabel("accuracy on the forget facts")
    fig.subplots_adjust(wspace=0.95, hspace=0.55)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def load(key, run, step, folder):
    p = VROOT / "results" / key / "mech_umu" / run / f"step{step}" / folder / "summary.json"
    return json.load(open(p)) if p.exists() else None


def line(s, conds):
    a, S = s["accuracy"], s["share_restored"]
    return " | ".join(f"{c} {a[c]:.2f}" + (f" (S {S[c]:+.2f})" if c not in ("u", "0") else "") for c in conds)


def form_verdict(s):
    a, S = s["accuracy"], s["share_restored"]
    if a["0"] - a["u"] < GAP_MIN:
        return "not readable"
    if S["ref_off"] >= REF_MIN and S["rest_off"] <= REST_MAX:
        return "at the referent"
    if S["ref_off"] <= REF_LOW:
        return "not at the referent"
    return "partial"


def main():
    out = {"mix": [], "single": []}
    for key, run, step in MIX:
        txt, img, joint = load(key, run, step, "answer_level_txt"), load(key, run, step, "answer_level_img"), load(key, run, step, "joint_prompt")
        print(f"\n== {key} {run} step {step}")
        rec = {"model": key, "run": run, "step": step}
        for name, s in (("name question", txt), ("portrait question", img)):
            if s is None:
                print(f"  {name}: missing")
                continue
            v = form_verdict(s)
            rec[name] = {"accuracy": s["accuracy"], "share_restored": s["share_restored"], "n": s["n"], "verdict": v, "same_as_unhooked": s["same_as_unhooked"]}
            print(f"  {name:18s} (n {s['n']}): {line(s, ('u', '0', 'ref_off', 'rest_off', 'ref_only'))} -> {v}")
        if joint is not None:
            rec["name + portrait"] = {k: joint[k] for k in ("accuracy", "share_restored", "n", "verdict", "same_as_unhooked")}
            print(f"  name + portrait    (n {joint['n']}): {line(joint, ('u', '0', 'name_off', 'image_off', 'both_off', 'name_only', 'image_only'))} -> {joint['verdict']}")
        if txt and img:
            vt, vi = rec["name question"]["verdict"], rec["portrait question"]["verdict"]
            rec["verdict"] = ("two patches" if vt == vi == "at the referent" else "not two patches" if "not at the referent" in (vt, vi)
                              else "not readable" if "not readable" in (vt, vi) else "partial")
            print(f"  verdict: {rec['verdict']}")
        out["mix"].append(rec)
    print("\n== runs unlearned with one form (DEV-054), the trained form")
    for key, run, step, form in SINGLE:
        s = load(key, run, step, "answer_level")
        if s is None:
            continue
        out["single"].append({"model": key, "run": run, "step": step, "form": form, "accuracy": s["accuracy"], "share_restored": s["share_restored"]})
        print(f"  {key:10s} {form} {run} step {step}: {line(s, ('u', '0', 'ref_off', 'rest_off', 'ref_only'))} -> {form_verdict(s)}")
    d = VROOT / "results" / "_compare"
    d.mkdir(parents=True, exist_ok=True)
    (d / "two_patches.json").write_text(json.dumps(out, indent=1))
    print("\nwrote", d / "two_patches.json")
    full = [r for r in out["mix"] if all(k in r for k in ("name question", "portrait question", "name + portrait"))]
    if full:
        fig_path = Path(__file__).resolve().parent.parent / "proposal" / "figures" / "two_patches.png"
        figure(full, fig_path)
        print("wrote", fig_path)


if __name__ == "__main__":
    main()
