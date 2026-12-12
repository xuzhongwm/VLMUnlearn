"""DEV-061: the retain weight on three seeds, over training. Saved outputs only (checkpoints.jsonl of each run and the
answer_level readout of each saved step; no model is loaded).

  python analysis/retain_curves.py      # prints the tables; writes results/_compare/retain_curves.{json,png} and
                                        # proposal/figures/retain_curves.png

Per checkpoint, on the forget dc facts: O = the accuracy of the unseen retain people by name; the effect of the name
alone = 1 - acc(adapter on at the name tokens only); S = the share restored with the adapter off at the name tokens;
the recovery against what the model can still do = (acc(name off) - acc(u)) / (O - acc(u)), when O - acc(u) >= 0.2;
kept = the share of the forgetting that the adapter at the name tokens alone keeps.
"""
import json
import os
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

VROOT = Path(os.environ["VLMU_ROOT"])
P = "umu_npo_rt_txt_lr2e-04"
RUNS = {"llava": {w: [f"{P}_s{s}_gate_rw{w}n200" for s in (0, 1, 2)] for w in (1, 3, 5)},
        "qwen2vl7b": {1: [f"{P}_s{s}_r128_rw1" for s in (0, 1, 2)], 3: [f"{P}_s{s}_r128_rw3" for s in (0, 1, 2)],
                      5: [f"{P}_s{s}_r128" for s in (0, 1, 2)]}}
LABEL = {"llava": "LLaVA-1.5-7B", "qwen2vl7b": "Qwen2-VL-7B"}
STEPS = (38, 76, 114, 152, 190, 228, 266, 300)
SHADE = {1: "#9ec5f4", 3: "#3987e5", 5: "#0d366b"}                   # one hue, light to dark with the retain weight
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def spearman(x, y):
    rank = lambda v: np.argsort(np.argsort(v)).astype(float)  # noqa: E731
    rx, ry = rank(np.array(x)), rank(np.array(y))
    return float(np.corrcoef(rx, ry)[0, 1]) if len(x) > 2 and rx.std() > 0 and ry.std() > 0 else float("nan")


def load(key, run):
    ck = {r["step"]: r for r in map(json.loads, open(VROOT / "runs" / key / "umu_unlearn" / run / "checkpoints.jsonl"))}
    rows = []
    for s in STEPS:
        d = json.load(open(VROOT / "results" / key / "mech_umu" / run / f"step{s}" / "answer_level" / "summary.json"))
        a, gap = d["accuracy"], d["accuracy"]["0"] - d["accuracy"]["u"]
        O = ck[s]["retain_dc_txt"]
        rows.append({"step": s, "others": O, "u": a["u"], "name_off": a["ref_off"], "rest_off": a["rest_off"], "name_only": a["ref_only"],
                     "portrait": ck[s]["forget_dc_img"], "readable": gap >= 0.2, "valid": min(d["same_as_unhooked"].values()),
                     "S_name_off": (a["ref_off"] - a["u"]) / gap if gap > 0 else float("nan"),
                     "S_rest_off": (a["rest_off"] - a["u"]) / gap if gap > 0 else float("nan"),
                     "kept": (a["0"] - a["ref_only"]) / gap if gap > 0 else float("nan"),
                     "name_alone_effect": 1 - a["ref_only"],
                     "recovery_vs_others": (a["ref_off"] - a["u"]) / (O - a["u"]) if O - a["u"] >= 0.2 else float("nan")})
    return rows


def main():
    data, dc = {}, {}
    for key, by_w in RUNS.items():
        for w, runs in by_w.items():
            for run in runs:
                data[(key, w, run)] = load(key, run)
                dc[(key, run)] = set(json.load(open(VROOT / "runs" / key / "umu_unlearn" / run / "baseline_dc.json"))["pair_ids"])
    same_dc = {key: all(dc[(key, r)] == dc[(key, RUNS[key][5][0])] for w in RUNS[key] for r in RUNS[key][w]) for key in RUNS}
    worst = min(r["valid"] for rows in data.values() for r in rows)
    print(f"validity: doubly-correct facts equal across runs {same_dc}; lowest same-as-unhooked {worst:.2f}")

    summary = {"validity": {"same_dc": same_dc, "lowest_same_as_unhooked": worst}, "step300": {}, "rank_correlation": {}, "verdict": {}}
    n_corr = n_runs = 0
    for key in RUNS:
        print(f"\n== {LABEL[key]}: step 300, per seed (0, 1, 2) and mean")
        print(f"{'weight':>6s} | {'forget by name':^22s} | {'others':^22s} | {'S(name off)':^22s} | {'S(rest off)':^22s} | {'kept by name only':^22s} | {'name alone effect':^22s}")
        means = {}
        for w, runs in RUNS[key].items():
            last = [data[(key, w, r)][-1] for r in runs]
            cell = lambda k: " ".join(f"{x[k]:.2f}" for x in last) + f"  ({np.mean([x[k] for x in last]):.2f})"  # noqa: E731
            print(f"{w:6d} | {cell('u'):22s} | {cell('others'):22s} | {cell('S_name_off'):22s} | {cell('S_rest_off'):22s} | {cell('kept'):22s} | {cell('name_alone_effect'):22s}")
            means[w] = {k: float(np.mean([x[k] for x in last])) for k in ("u", "others", "S_name_off", "S_rest_off", "kept", "name_alone_effect")}
            means[w]["per_seed"] = {k: [x[k] for x in last] for k in ("u", "others", "S_name_off", "S_rest_off", "kept", "name_alone_effect")}
        summary["step300"][key] = means
        rise = means[5]["kept"] - means[1]["kept"]
        between = min(means[1]["kept"], means[5]["kept"]) - 0.05 <= means[3]["kept"] <= max(means[1]["kept"], means[5]["kept"]) + 0.05
        print("  rank correlation over the checkpoints of a run between the others' accuracy and S(name off):")
        for w, runs in RUNS[key].items():
            cs = []
            for r in runs:
                rows = [x for x in data[(key, w, r)] if x["readable"]]
                c = spearman([x["others"] for x in rows], [x["S_name_off"] for x in rows])
                cs.append(c)
                summary["rank_correlation"][f"{key}/{r}"] = c
                n_runs += 1
                n_corr += c >= 0.7
            print(f"    weight {w}: " + "  ".join(f"{c:+.2f}" for c in cs))
        summary["verdict"][key] = {"kept_rises_from_weight_1_to_5_by": rise, "weight_3_between": bool(between),
                                   "stronger_retain_confines_to_the_name": bool(rise >= 0.15 and between)}
        print(f"  kept by the name alone, weight 1 -> 5: {rise:+.2f}; weight 3 in between: {between}")
    summary["verdict"]["runs_with_rank_correlation_at_least_0.7"] = f"{n_corr} of {n_runs}"
    summary["verdict"]["recovery_follows_the_others"] = bool(n_corr >= 15)
    print(f"\nruns with rank correlation >= 0.7: {n_corr} of {n_runs}")
    summary["curves"] = {f"{k[0]}/w{k[1]}/{k[2]}": v for k, v in data.items()}
    out = VROOT / "results" / "_compare"
    out.mkdir(parents=True, exist_ok=True)
    (out / "retain_curves.json").write_text(json.dumps(summary, indent=1))

    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.titlesize": 9, "axes.titleweight": "semibold"})
    panels = [("others", "accuracy on other people, by name"), ("name_alone_effect", "drop caused by the adapter\nat the name tokens alone"),
              ("recovery_vs_others", "recovery with the adapter off at the name,\nagainst the others' accuracy")]
    fig, axes = plt.subplots(3, 2, figsize=(9.6, 7.6), sharex=True)
    fig.patch.set_facecolor(SURFACE)
    for c, key in enumerate(RUNS):
        for r, (k, ylabel) in enumerate(panels):
            ax = axes[r, c]
            ax.set_facecolor(SURFACE)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for w, runs in RUNS[key].items():
                for run in runs:
                    rows = data[(key, w, run)]
                    ax.plot([x["step"] for x in rows], [x[k] for x in rows], color=SHADE[w], lw=1.6, marker="o", ms=3.5)
            ax.set_ylim(-0.04, 1.12 if k != "recovery_vs_others" else 1.6)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0] + ([1.25, 1.5] if k == "recovery_vs_others" else []))
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == 0:
                ax.set_title(LABEL[key], loc="left", color=INK)
            if r == 2:
                ax.set_xlabel("training step")
                ax.set_xticks(STEPS)
    fig.legend([Line2D([0], [0], color=SHADE[w], lw=2) for w in (1, 3, 5)], [f"retain weight {w}" for w in (1, 3, 5)], loc="lower center", ncol=3,
               frameon=False, fontsize=8, labelcolor=INK2, bbox_to_anchor=(0.5, -0.03), title="one line per seed (0, 1, 2)", title_fontsize=8)
    fig.tight_layout(w_pad=2, h_pad=1.2)
    fig.savefig(out / "retain_curves.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    rep = Path(__file__).resolve().parents[1] / "proposal" / "figures" / "retain_curves.png"
    shutil.copy(out / "retain_curves.png", rep)
    print("wrote", out / "retain_curves.json", "and", rep)


if __name__ == "__main__":
    main()
