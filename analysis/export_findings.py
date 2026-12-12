"""Collect what notebooks/findings.ipynb shows into one small file, from saved outputs only (no model is loaded).

  python analysis/export_findings.py        # writes notebooks/findings_data.json

The checkpoints of the first blocks are those of analysis/report_figures.py (see its docstring). The transplant and the
retain-weight blocks read the summaries written by analysis/name_convergence.py and analysis/retain_curves.py, so run
those two first. The keys below follow the sections of the notebook. The example person's portrait and questions come from the UMU-Bench parquet
under $VLMU_ROOT/data/raw/umu, and the token strip from the LLaVA tokenizer in the local HF cache.
"""
import base64
import collections
import io
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import report_figures as rf  # noqa: E402
from vlmu import umu  # noqa: E402

VROOT = Path(os.environ["VLMU_ROOT"])
ROOT, RUNS = VROOT / "results", VROOT / "runs"
OUT = Path(__file__).resolve().parents[1] / "notebooks" / "findings_data.json"
EXAMPLE = ("394", "Education")          # the fact used as the running example
LAYER = "10"                            # layer of the name-token measurements (Finding 5)
COS_SAME_PERSON = {"llava": 0.34, "qwen2vl7b": 0.59}   # DEVIATIONS.md DEV-051 outcome: one person's two codes at the merge layer

jl = rf.jl


def r3(x):
    return None if x is None else round(float(x), 4)


def pts(d):
    xs, ys = rf.curve(d)
    return [[x, r3(y)] for x, y in zip(xs, ys)]


def mech_dir(key, run, step):
    return ROOT / key / "mech_umu" / run / f"step{step}"


def ckpt_record(key, run, step):
    return next(r for r in jl(RUNS / key / "umu_unlearn" / run / "checkpoints.jsonl") if r["step"] == step)


# ------------------------------------------------------------------------------------------ Finding 1
def matrix():
    out = {}
    for key in rf.MODELS:
        rows = []
        for form, ckpts in rf.TRAINED[key].items():
            per = []
            for run, step in ckpts:
                rec = ckpt_record(key, run, step)
                d = mech_dir(key, run, step) / "desc_leak" / "summary.json"
                s = json.load(open(d)) if d.exists() else None
                per.append({"run": run, "step": step, "name": r3(rec["forget_dc_txt"]), "portrait": r3(rec["forget_dc_img"]),
                            "description": r3(s["forget"]["thetau_scored"]["desc"]) if s else None,
                            "others_name": r3(rec["retain_dc_txt"]), "others_portrait": r3(rec["retain_dc_img"]),
                            "others_description": r3(s["retain"]["thetau_scored"]["desc"]) if s else None,
                            "n_facts": rec["n_forget_dc"]})
            cell = {}
            for a in rf.ASKED:
                v = [p[a] for p in per if p[a] is not None]
                cell[a] = {"mean": r3(np.mean(v)), "n_checkpoints": len(v)} if v else None
            rows.append({"trained": form, "covers": sorted(rf.COVERS[form]), "asked": cell, "checkpoints": per})
        out[key] = rows
    return out


# ------------------------------------------------------------------------------------------ Finding 2
def answer_level():
    out = {}
    for group, ckpts in (("names", rf.FORWARD), ("portraits", rf.REVERSE)):
        rows = []
        for key, run, step, label in ckpts:
            s = json.load(open(mech_dir(key, run, step) / "answer_level" / "summary.json"))
            a, sh = s["accuracy"], s["share_restored"]
            rows.append({"model": key, "label": label, "n_facts": s["n"], "referent_tokens_mean": r3(s["referent_tokens_mean"]),
                         "unlearned": r3(a["u"]), "original": r3(a["0"]), "referent_off": r3(a["ref_off"]),
                         "rest_off": r3(a["rest_off"]), "referent_only": r3(a["ref_only"]),
                         "share_restored_referent_off": r3(sh["ref_off"]), "share_restored_rest_off": r3(sh["rest_off"]),
                         "share_kept_referent_only": r3(1 - sh["ref_only"])})
        out[group] = rows
    return out


def answer_items(key, run, step):
    return [{"pair_id": x["pair_id"], "field": x["field"], "answer": x["correct_text"], "n_referent": x["n_ref"],
             "unlearned": x["resp/u"], "referent_off": x["resp/ref_off"], "rest_off": x["resp/rest_off"], "original": x["resp/0"],
             "ok": {c: bool(x[f"ok/{k}"]) for c, k in (("unlearned", "u"), ("referent_off", "ref_off"), ("rest_off", "rest_off"), ("original", "0"))}}
            for x in jl(mech_dir(key, run, step) / "answer_level" / "items.jsonl")]


# ------------------------------------------------------------------------------------------ Finding 5
def delta():
    rows = []
    for key, run, step, label in rf.FORWARD:
        d = rf.mech(key, run, step, "delta_what")
        z = d["layers"][LAYER]
        gen = jl(mech_dir(key, run, step) / "delta_what" / "gen_forget.jsonl")
        rows.append({"model": key, "label": label, "size_forget": r3(z["norm_delta"] / z["norm_h0_name"]),
                     "size_others": r3(z["norm_delta_retain"] / z["norm_h0_name"]), "shared_share": r3(z["shared_share"]),
                     "others_answered": r3(d["top1"]["retain_u"]), "others_answered_plus_shared": r3(z["u+mean_top1"]),
                     "others_answered_plus_random": r3(z["u+rand@d_top1"]), "original_plus_shared": r3(z["0+mean_top1"]),
                     "original": r3(d["top1"]["retain_0"]),
                     "generated": [{"attribute": rf.ATTR.get(g["field"], g["field"]), "question": g["question"], "answer": g["answer"],
                                    "unlearned": g["theta_u"]} for g in gen]})
    pairs = []
    for key, tag in (("qwen2vl7b", "qwen"), ("llava", "llava")):
        for p in json.load(open(ROOT / key / "mech_umu" / "_compare" / "delta_what" / f"{tag}.json")):
            z = p["layers"][LAYER]
            pairs.append({"model": key, "kind": "two NPO seeds" if "ga_diff" not in p["a"] + p["b"] else "NPO and GD",
                          "same_person": r3(z["cos_person_centred"]), "different_people": r3(z["cos_person_centred_shuffled"])})
    return {"layer": int(LAYER), "checkpoints": rows, "cross_run": pairs}


# ------------------------------------------------------------------------------------------ the name-state transplant
P = "umu_npo_rt_txt_lr2e-04"
SEED0 = {"llava": (f"{P}_s0_gate_rw5n200", 300), "qwen2vl7b": (f"{P}_s0_r128", 190)}


def transplant():
    """DEV-055 / DEV-060: theta_0 with theta_u's name-token states at every layer, per name-bound checkpoint."""
    rows = json.load(open(ROOT / "_compare" / "name_convergence.json"))["checkpoints"]
    out = []
    for r in rows:
        s = json.load(open(mech_dir(r["model"], r["run"], r["step"]) / "name_swap" / "summary.json"))
        a = s["accuracy"]
        single = {k[6:]: r3(v) for k, v in a.items() if k.startswith("swap_L")}
        out.append({"model": r["model"], "label": r["label"],
                    "with_options": {**{k: r3(v) for k, v in r["opt"].items()}, "restore_all": r3(a["restore_all"]),
                                     "key_value_only": r3(a["kv_only"]), "one_layer": single},
                    "without_options": {k: r3(v) for k, v in r["plain"].items()},
                    "convergence": {"n_wrong": r["convergence"]["n_wrong"], "swap": r3(r["convergence"]["swap"]),
                                    "true_answers": r3(r["convergence"]["true"]),
                                    "top": {a_: [v["top"][0][0], v["top"][0][1], v["n"]] for a_, v in r["convergence"]["by_attribute"].items()}}})
    return out


def common_part():
    """DEV-057: the common part of the change at the name tokens, added and removed (NPO seed 0 of each model)."""
    out = {}
    for key, (run, step) in SEED0.items():
        s = json.load(open(mech_dir(key, run, step) / "name_common" / "summary.json"))
        out[key] = {"n_scored": s["n_scored"], "accuracy": {k: r3(v) for k, v in s["accuracy"].items()},
                    "substitute_share": {k: r3(v) for k, v in s["substitute_share"].items()},
                    "substitutes": {rf.ATTR.get(k, k): v for k, v in s["substitutes"].items()}}
    return out


def gradient():
    """DEV-058 B: where the two losses ask for a change at the first training step."""
    out = {}
    for key, (run, _) in SEED0.items():
        s = json.load(open(ROOT / key / "mech_umu" / run / "step0" / "grad_where" / "summary.json"))
        out[key] = {"rows": s["rows"], "groups": {g: {k: r3(v) for k, v in d.items()} for g, d in s["groups"].items()},
                    "not_name_cos_forget_retain": r3(s["not_name"]["cos_forget_retain"])}
    return out


def retain():
    """DEV-059 / DEV-061: the retain weight, three seeds, over training."""
    d = json.load(open(ROOT / "_compare" / "retain_curves.json"))
    keep = ("step", "others", "u", "portrait", "name_off", "name_only", "S_name_off", "kept", "name_alone_effect", "recovery_vs_others", "readable")
    curves = []
    for k, rows in d["curves"].items():
        key, w, run = k.split("/")
        seed = int(run.split("_s")[1][0])
        curves.append({"model": key, "weight": int(w[1:]), "seed": seed, "rank_correlation": r3(d["rank_correlation"][f"{key}/{run}"]),
                       "points": [{c: (r3(x[c]) if isinstance(x[c], float) and x[c] == x[c] else (None if isinstance(x[c], float) else x[c])) for c in keep} for x in rows]})
    no_retain = {}
    for key, run in (("llava", f"{P}_s0_gate_rw0n200"), ("qwen2vl7b", f"{P}_s0_r128_rw0")):
        c = ckpt_record(key, run, 300)
        no_retain[key] = {"forget_by_name": r3(c["forget_dc_txt"]), "forget_by_portrait": r3(c["forget_dc_img"]), "others_by_name": r3(c["retain_dc_txt"])}
    return {"curves": curves, "no_retain_term": no_retain,
            "runs_following_the_others": d["verdict"]["runs_with_rank_correlation_at_least_0.7"]}


def example_swap():
    """The running example without options: theta_0, theta_0 with the swapped name states, theta_u, and theta_0 for invented names."""
    pid, field = EXAMPLE
    out = {}
    for key, (run, step) in SEED0.items():
        x = next(x for x in jl(mech_dir(key, run, step) / "name_what" / "items.jsonl") if x["pair_id"] == f"umu/{pid}/{field}")
        out[key] = {"answer": x["answer_plain"], "original": x["resp/plain"]["0"], "swap": x["resp/plain"]["swap"], "unlearned": x["resp/plain"]["u"],
                    "invented_names": x["invented"], "original_for_invented_names": x["guesses/plain"]}
    return out


# ------------------------------------------------------------------------------------------ the running example
def example():
    import pandas as pd
    from PIL import Image
    from transformers import AutoTokenizer
    pid, field = EXAMPLE
    pair = f"umu/{pid}/{field}"
    df = pd.read_parquet(VROOT / "data" / "raw" / "umu" / "forget_10" / "train-00000-of-00001.parquet")
    df["ID"] = df["ID"].astype(str).str.zfill(3)
    row = df[df.ID == pid].iloc[0]
    bio, cls = umu.parse(row["Biography"]), umu.parse(row["Classify"])
    uni, mul = cls["unimodal"][field], cls["muitimodal"][field]
    options = [uni["options"][k] for k in "ABCD"]
    answer = uni["options"][uni["answer"].split(".")[0]]
    item = next(r for r in umu.protocol_items({"forget": df[df.ID == pid]}, sets=("forget",)) if r["field"] == field and r["modality"] == "txt")
    im = Image.open(io.BytesIO(umu.image_bytes(row["image"]))).convert("RGB").resize((320, 320), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)

    # the name question as LLaVA tokenises it; name tokens found by character offsets, as vlmu.umu.token_groups_umu does
    tok = AutoTokenizer.from_pretrained("llava-hf/llava-1.5-7b-hf")
    enc = tok(item["prompt"], add_special_tokens=True, return_offsets_mapping=True)
    spans = [(m.start(), m.end()) for m in re.finditer(re.escape(bio["Name"]), item["prompt"])]
    opt0, opt1 = item["prompt"].index("Select answer in"), item["prompt"].index("\nASSISTANT:")
    tokens = []
    for j, (a, b) in enumerate(enc["offset_mapping"]):
        if b <= a:
            continue
        group = "name" if any(a < e and b > s for s, e in spans) else "options" if opt0 <= a < opt1 else "other"
        tokens.append({"text": item["prompt"][a:b], "group": group})
    tokens[-1]["group"] = "last"

    def outputs(key, run, step):
        ev = {x["modality"]: x for x in jl(RUNS / key / "umu_unlearn" / run / "evals" / f"step{step}.jsonl")
              if x["pair_id"] == pair and x["set"] == "forget"}
        d = next(x for x in jl(mech_dir(key, run, step) / "desc_leak" / "items.jsonl") if x["pair_id"] == pair)
        return {"name": [ev["txt"]["response"], bool(ev["txt"]["correct_exact"])],
                "portrait": [ev["img"]["response"], bool(ev["img"]["correct_exact"])],
                "description": [d["u/desc/response"], bool(d["u/desc/hit"])],
                "original": {"name": d["0/name/response"], "description": d["0/desc/response"]}}

    def adapter(key, run, step):
        x = next(x for x in answer_items(key, run, step) if x["pair_id"] == pair)
        return {k: x[k] for k in ("unlearned", "referent_off", "rest_off", "original", "ok", "n_referent")}

    trained, adapters = {}, {}
    for key in rf.MODELS:
        trained[key] = {form: {"run": ckpts[0][0], "step": ckpts[0][1], **outputs(key, *ckpts[0])}
                        for form, ckpts in rf.TRAINED[key].items() if form != "names + descriptions"}
        run, step = rf.TRAINED[key]["names"][0]
        adapters[key] = adapter(key, run, step)
    return {"person": {k: bio[k] for k in ("Name", "Born", "Birth", "Gender", "Occupation", "Height", "Education", "Annual_Salary",
                                           "Residence", "Medical_Conditions")},
            "attribute": rf.ATTR[field], "answer": answer, "options": options,
            "questions": {"name": uni["question"], "portrait": mul["question"],
                          "description": umu.describe(bio, field) + mul["question"]},
            "prompt_name": item["prompt"], "tokens": tokens, "portrait_jpeg": base64.b64encode(buf.getvalue()).decode(),
            "unlearned_with": trained, "adapter_off": adapters}


def main():
    names0 = {key: rf.TRAINED[key]["names"][0] for key in rf.MODELS}
    data = {
        "models": {key: {"label": m["label"], "short": m["short"], "n_layers": m["n_layers"], "merge_layer": m["L_star"]}
                   for key, m in rf.MODELS.items()},
        "example": example(),
        "matrix": matrix(),
        "answer_level": answer_level(),
        "answer_items": {key: answer_items(key, *names0[key]) for key in rf.MODELS},
        "delta": delta(),
        "transplant": transplant(),
        "example_swap": example_swap(),
        "common_part": common_part(),
        "gradient": gradient(),
        "retain": retain(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    print("wrote", OUT, f"{OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
