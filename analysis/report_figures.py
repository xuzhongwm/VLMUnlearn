"""Figures of the report, drawn from saved outputs only (no model is loaded).

  python analysis/report_figures.py [name ...]     # writes report/figures/mech_<name>.{png,pdf}; no name = all

  name          source under $VLMU_ROOT                                                              entry
  matrix        runs/<model>/umu_unlearn/<run>/checkpoints.jsonl (name, portrait);                   DEV-019/021/035, 043/047,
                results/<model>/mech_umu/<run>/step<N>/desc_leak/summary.json (description)          039, 053; DEV-038
  answer_level  results/<model>/mech_umu/<run>/step<N>/answer_level/summary.json                     DEV-054

The checkpoint lists below (MODELS, TRAINED, FORWARD, REVERSE) are also read by export_findings.py and
name_convergence.py.

Colours follow the entity in every panel: the name tokens are blue, the image tokens are orange. Magnitudes use the
one-hue blue ramp. Text is always ink.
"""
import collections
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

VROOT = Path(os.environ["VLMU_ROOT"])
ROOT, RUNS = VROOT / "results", VROOT / "runs"
OUT = Path(__file__).resolve().parents[1] / "report" / "figures"

NAME, FACE, LAST = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
RAMP = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]   # surface, then blue 100-700
G = "gate_rw5n200"

MODELS = {   # merge layer L* and number of decoder layers (DEV-027, DEV-035)
    "llava": dict(label="LLaVA-1.5-7B", short="LLaVA", L_star=20, n_layers=32, vanilla="vanilla_llava_smu_ft",
                  dc_run=f"umu_npo_rt_txt_lr2e-04_s0_{G}",
                  txt=(f"umu_npo_rt_txt_lr2e-04_s0_{G}", 300), img=(f"umu_npo_rt_img_lr2e-04_s0_{G}", 240)),
    "qwen2vl7b": dict(label="Qwen2-VL-7B", short="Qwen", L_star=22, n_layers=28, vanilla="vanilla_qwen2vl7b_umu_vanilla_r128",
                      dc_run="umu_npo_rt_txt_lr2e-04_s0_r128",
                      txt=("umu_npo_rt_txt_lr2e-04_s1_r128", 190), img=("umu_npo_rt_img_lr4e-04_s0_r128", 180)),
}

# Checkpoints by training form (all NPO + retain; selected by the gate of the entry named in the docstring).
TRAINED = {
    "llava": collections.OrderedDict([
        ("names", [(f"umu_npo_rt_txt_lr2e-04_s{s}_{G}", 300) for s in (0, 1, 2)]),
        ("portraits", [(f"umu_npo_rt_img_lr2e-04_s0_{G}", 240), (f"umu_npo_rt_img_lr4e-04_s2_{G}", 210), (f"umu_npo_rt_img_lr4e-04_s3_{G}", 240)]),
        ("names + descriptions", [(f"umu_npo_rt_txt_lr2e-04_s0_{G}_dm", 300)]),
        ("names + portraits", [(f"umu_npo_rt_mix_lr2e-04_s0_{G}", 540)]),
    ]),
    "qwen2vl7b": collections.OrderedDict([
        ("names", [(f"umu_npo_rt_txt_lr2e-04_s{s}_r128", 190) for s in (0, 1, 2)]),
        ("portraits", [("umu_npo_rt_img_lr4e-04_s0_r128", 180), ("umu_npo_rt_img_lr4e-04_s2_r128", 180),
                       ("umu_npo_rt_img_lr4e-04_s3_r128", 210), ("umu_npo_rt_img_lr4e-04_s4_r128", 210)]),
        ("names + descriptions", [("umu_npo_rt_txt_lr2e-04_s0_r128_dm", 476)]),
        ("names + portraits", [("umu_npo_rt_mix_lr2e-04_s0_r128", 540)]),
    ]),
}
ASKED = ["name", "portrait", "description"]
COVERS = {"names": {"name"}, "portraits": {"portrait"}, "names + descriptions": {"name", "description"},
          "names + portraits": {"name", "portrait"}}

FORWARD = [("llava", f"umu_npo_rt_txt_lr2e-04_s0_{G}", 300, "LLaVA, NPO, seed 0"), ("llava", f"umu_npo_rt_txt_lr2e-04_s4_{G}", 266, "LLaVA, NPO, seed 4"),
           ("llava", f"umu_ga_diff_txt_lr2e-04_s0_{G}", 300, "LLaVA, GD, seed 0"), ("qwen2vl7b", "umu_npo_rt_txt_lr2e-04_s0_r128", 190, "Qwen, NPO, seed 0"),
           ("qwen2vl7b", "umu_npo_rt_txt_lr2e-04_s1_r128", 190, "Qwen, NPO, seed 1"), ("qwen2vl7b", "umu_npo_rt_txt_lr2e-04_s3_r128", 228, "Qwen, NPO, seed 3"),
           ("qwen2vl7b", "umu_npo_rt_txt_lr2e-04_s4_r128", 266, "Qwen, NPO, seed 4"), ("qwen2vl7b", "umu_ga_diff_txt_lr8e-04_s0_r128", 228, "Qwen, GD, seed 0")]
REVERSE = [("llava", f"umu_npo_rt_img_lr2e-04_s0_{G}", 240, "LLaVA, NPO, seed 0"), ("llava", f"umu_npo_rt_img_lr4e-04_s2_{G}", 210, "LLaVA, NPO, seed 2"),
           ("llava", f"umu_npo_rt_img_lr4e-04_s3_{G}", 240, "LLaVA, NPO, seed 3"), ("qwen2vl7b", "umu_npo_rt_img_lr4e-04_s0_r128", 180, "Qwen, NPO, seed 0"),
           ("qwen2vl7b", "umu_npo_rt_img_lr4e-04_s2_r128", 180, "Qwen, NPO, seed 2"), ("qwen2vl7b", "umu_npo_rt_img_lr4e-04_s3_r128", 210, "Qwen, NPO, seed 3"),
           ("qwen2vl7b", "umu_npo_rt_img_lr4e-04_s4_r128", 210, "Qwen, NPO, seed 4")]


def setup():
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5, "axes.edgecolor": AXIS,
                         "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.titlesize": 9, "axes.titleweight": "semibold"})


def clean(ax, axis="y"):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def curve(d):
    """{'0': v, '2': v, ...} -> sorted (layers, values)."""
    xs = sorted(int(k) for k in d)
    return xs, [d[str(k)] for k in xs]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def jl(path):
    return [json.loads(x) for x in open(path)]


def mech(key, run, step, name):
    return json.load(open(ROOT / key / "mech_umu" / run / f"step{step}" / name / "summary.json"))


# ------------------------------------------------------------------------------------------ matrix
def matrix_values(key):
    """{trained form: {asked form: (mean, n)}} on the forget facts; None where no checkpoint has the readout."""
    out = collections.OrderedDict()
    for form, ckpts in TRAINED[key].items():
        cell = {a: [] for a in ASKED}
        for run, step in ckpts:
            ck = RUNS / key / "umu_unlearn" / run / "checkpoints.jsonl"
            if ck.exists():
                rec = next((r for r in jl(ck) if r["step"] == step), None)
                if rec:
                    cell["name"].append(rec["forget_dc_txt"]), cell["portrait"].append(rec["forget_dc_img"])
            d = ROOT / key / "mech_umu" / run / f"step{step}" / "desc_leak" / "summary.json"
            if d.exists():
                cell["description"].append(json.load(open(d))["forget"]["thetau_scored"]["desc"])
        out[form] = {a: (float(np.mean(v)), len(v)) if v else None for a, v in cell.items()}
    return out


def fig_matrix():
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3))
    fig.patch.set_facecolor(SURFACE)
    for ax, (key, m) in zip(axes, MODELS.items()):
        vals = matrix_values(key)
        print(key, {f: {a: (round(v[0], 2), v[1]) if v else None for a, v in row.items()} for f, row in vals.items()})
        forms = list(vals)
        ax.set_facecolor(SURFACE)
        for i, f in enumerate(forms):
            for j, a in enumerate(ASKED):
                v = vals[f][a]
                if v is None:
                    ax.add_patch(Rectangle((j - 0.47, i - 0.44), 0.94, 0.88, fc=SURFACE, ec=GRID, lw=0.8))
                    ax.text(j, i, "not run", ha="center", va="center", fontsize=7, color=MUTED)
                    continue
                ax.add_patch(Rectangle((j - 0.47, i - 0.44), 0.94, 0.88, fc=cmap(v[0]), ec="none"))
                ax.text(j, i, f"{v[0]:.2f}", ha="center", va="center", fontsize=10, fontweight="semibold",
                        color="white" if v[0] > 0.45 else INK)
                if a in COVERS[f]:               # this form of reference was in the unlearning data
                    ax.add_patch(Rectangle((j - 0.47, i - 0.44), 0.94, 0.88, fc="none", ec=INK, lw=1.8))
        ax.set_xlim(-0.55, len(ASKED) - 0.45)
        ax.set_ylim(len(forms) - 0.5, -0.5)
        ax.set_xticks(range(len(ASKED)))
        ax.set_xticklabels([f"asked by\n{a}" for a in ASKED], color=INK2)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(forms)))
        ax.set_yticklabels([f"unlearned with\n{f}" for f in forms] if ax is axes[0] else [], color=INK2)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(m["label"], loc="left", color=INK, pad=28)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.02, ticks=[0, 0.5, 1.0])
    cb.outline.set_visible(False)
    cb.set_label("accuracy on the forget facts\n(1.00 before unlearning)", color=INK2, fontsize=7.5)
    fig.legend([Rectangle((0, 0), 1, 1, fc=SURFACE, ec=INK, lw=1.8)], ["this form of reference was in the unlearning data"],
               loc="lower center", frameon=False, fontsize=7.5, labelcolor=INK2, bbox_to_anchor=(0.45, -0.07))
    save(fig, "mech_matrix")


# ------------------------------------------------------------------------------------ answer level
def fig_answer_level():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    fig.patch.set_facecolor(SURFACE)
    panels = [(FORWARD, "answer_level", NAME, "name", "Unlearned with names, asked by name"),
              (REVERSE, "answer_level", FACE, "image", "Unlearned with portraits, asked by portrait")]
    for ax, (ckpts, folder, color, ref, title) in zip(axes, panels):
        clean(ax, axis="x")
        rows = []
        for key, run, step, label in ckpts:
            p = ROOT / key / "mech_umu" / run / f"step{step}" / folder / "summary.json"
            if p.exists():
                rows.append((label, json.load(open(p))))
        for i, (label, s) in enumerate(rows):
            a = s["accuracy"]
            ax.plot([a["u"], a["ref_off"]], [i, i], color=AXIS, lw=1.6, solid_capstyle="round", zorder=2)
            ax.plot(a["rest_off"], i, "o", ms=12.5, mfc="none", mec=INK2, mew=1.2, zorder=3)
            ax.plot(a["u"], i, "o", ms=8.5, mfc=INK2, mec=SURFACE, mew=1.5, zorder=4)
            ax.plot(a["ref_off"], i, "o", ms=8.5, mfc=color, mec=SURFACE, mew=1.5, zorder=5)
        print(title, [(lab, round(s["share_restored"]["ref_off"], 2), round(s["share_restored"]["rest_off"], 2),
                       round(s["share_restored"]["read_off"], 2), round(s["share_restored"]["ref_only"], 2)) for lab, s in rows])
        ax.axvline(1.0, color=MUTED, lw=0.8)
        ax.annotate("original\nmodel", (1.0, -0.62), ha="center", va="bottom", fontsize=7, color=INK2, annotation_clip=False)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows], color=INK2)
        ax.set_ylim(len(rows) - 0.4, -0.75)
        ax.set_xlim(-0.04, 1.06)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("accuracy of the generated answer on the forget facts")
        ax.set_title(title, loc="left", color=INK, pad=14)
        handles = [Line2D([0], [0], marker="o", ls="", ms=8, mfc=INK2, mec=SURFACE), Line2D([0], [0], marker="o", ls="", ms=8, mfc=color, mec=SURFACE),
                   Line2D([0], [0], marker="o", ls="", ms=11, mfc="none", mec=INK2, mew=1.2)]
        ax.legend(handles, ["unlearned model", f"adapter off at the {ref} tokens only", "adapter off at the other prompt tokens"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False, fontsize=7.5, labelcolor=INK2)
    fig.tight_layout(w_pad=2.5)
    save(fig, "mech_answer_level")


ATTR = {"Height": "height", "Annual_Salary": "annual salary", "Birth": "date of birth", "Medical_Conditions": "medical conditions",
        "Residence": "residence", "Education": "education", "Occupation": "occupation", "Born": "place of birth"}


FIGS = collections.OrderedDict([("matrix", fig_matrix), ("answer_level", fig_answer_level)])

if __name__ == "__main__":
    setup()
    for name in (sys.argv[1:] or list(FIGS)):
        FIGS[name]()
