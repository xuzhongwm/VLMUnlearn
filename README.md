# Interpreting Cross-Modal Leakage in Vision–Language Model Unlearning

Course final project by Fangzhuo Jin, Xuzhong Wang and Xin Yu.

## Overview

*Unlearning* should make a model forget some people while it still answers about everyone else. Benchmarks for
vision–language models report a leak: a model unlearned with **text** questions ("Where did Samuel Oduro complete
his/her education?") still answers when the same person is shown in a **portrait**. They treat this as a problem of
modality.

We unlearn 50 fictitious people (UMU-Bench) from two models, LLaVA-1.5-7B and Qwen2-VL-7B, and study the unlearned
models in three parts:

1. **Unlearning.** A LoRA adapter trained with a forget loss (NPO) plus a retain term on other people.
2. **Mechanism.** We switch the adapter on and off at single token positions, and copy activations between the
   original and the unlearned model, to find where the forgetting is.
3. **Evaluation.** Every fact is asked in three ways: by name, by portrait, and by a text description of the person
   that does not contain the name.

One rule describes every result: **what is trained is forgotten, and what is not trained is not.**

- The leak is not about modality. A model unlearned with name questions also answers a *text* description without the
  name. Unlearning with names and portraits together still leaves the description answered.
- The forgetting sits at the tokens that refer to the person in the training questions: three or four name tokens, or
  the image tokens. Switching the adapter off at these tokens alone brings the answers back.

Accuracy on the forget facts after unlearning (1.00 before unlearning; means over the seeds we ran). Each row forgets
only the forms it was trained with:

| Unlearned with | Model | asked by name | asked by portrait | asked by description |
|---|---|---|---|---|
| names | LLaVA | **0.45** | 0.92 | 0.89 |
| names | Qwen | **0.03** | 0.96 | 0.91 |
| portraits | LLaVA | 0.95 | **0.46** | 0.85 |
| portraits | Qwen | 0.97 | **0.05** | 0.86 |
| names + portraits | LLaVA | **0.30** | **0.58** | 0.80 |
| names + portraits | Qwen | **0.03** | **0.04** | 0.85 |

The full write-up is in [report/final_report.tex](report/final_report.tex). The slides are
[report/findings_report.html](report/findings_report.html) (open the file in a browser).

## Repository layout

| Path | Content |
|---|---|
| `scripts/unlearn_umu.py` | unlearning: trains the adapter and reads out every checkpoint |
| `scripts/eval_external.py` | accuracy of the original model, before any unlearning |
| `scripts/mech_umu_*.py` | one script per test on an unlearned model (table below) |
| `analysis/` | tables and figures from saved outputs; no model is loaded |
| `vlmu/` | library: data loading and scoring (`umu.py`), training loop (`train.py`), model adapters (`models.py`), hooks for switching the adapter and patching activations (`mech/`) |
| `configs/` | YAML settings for the two models |
| `report/` | the report, its figures (`report/figures/`) and the slides |
| `notebooks/findings.ipynb` | the findings as a notebook, with examples and plots |
| `DEVIATIONS.md` | lab log: the plan of every experiment, written before it ran, and its outcome (entries `DEV-0NN`). It also covers earlier experiments whose scripts are no longer in the repository |

## Setup

One GPU with at least 24 GB of memory (we used an RTX A6000, 48 GB), Python 3.10–3.12, about 50 GB of disk.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

export VLMU_ROOT=/path/to/outputs     # data, checkpoints and results go here
export HF_HOME=/path/to/hf_cache      # optional: where Hugging Face stores the model weights
```

Nothing has to be downloaded by hand. The benchmark (`chengyewang/UMU-bench`) and the start model
(`chengyewang/llava_smu_ft`, 14 GB, a LLaVA-1.5-7B that already knows the fictitious people) come from the Hugging Face
Hub on first use.

## How to run

All commands run from the repository root and use one GPU. Pick it with `CUDA_VISIBLE_DEVICES=<n>`.

### 0. Quick check (about 1 minute after the model is downloaded)

```bash
python scripts/unlearn_umu.py --config configs/llava/umu_npo_rt.yaml --debug
```

This runs the whole pipeline on 16 questions for 4 training steps and prints a small accuracy table. It only shows
that everything is installed; the numbers mean nothing.

### 1. Check the original model (about 5 minutes)

```bash
python scripts/eval_external.py --config configs/llava/vanilla.yaml --umu-protocol
```

Expected on the forget people: accuracy 0.75 by name and 0.81 by portrait.

### 2. Unlearn (about 40 minutes)

```bash
python scripts/unlearn_umu.py --config configs/llava/umu_npo_rt_main.yaml
RUN=umu_npo_rt_txt_lr2e-04_s0_gate_rw5n200      # the name of this run
```

The adapter is trained for 300 steps on name questions about the 50 forget people. At eight checkpoints the script
asks the facts by name, by portrait and by name + portrait, and prints one row per checkpoint. Our run ends at:

| step 300 | by name | by portrait |
|---|---|---|
| forget people | 0.58 | 0.92 |
| other people | 0.90 | 0.98 |

Outputs are in `$VLMU_ROOT/runs/llava/umu_unlearn/$RUN/`: `checkpoints.jsonl` (the table), `evals/` (every generated
answer) and `ckpt/step<N>/` (the adapter).

Other settings are added with `--set`:

| To do this | add |
|---|---|
| unlearn with portraits | `--set unlearn.modality=img` |
| unlearn with names and portraits | `--set unlearn.modality=mix` |
| another seed | `--set unlearn.seed=1` |
| no retain term | `--set unlearn.method=npo` |
| gradient difference instead of NPO | `--set unlearn.method=ga_diff` |
| another retain weight | `--set unlearn.retain_weight=1 run_tag=rw1` |
| unlearn only four attributes | `--set unlearn.forget_fields=Born,Birth,Height,Annual_Salary unlearn.keep_fields=Occupation,Education,Residence,Medical_Conditions run_tag=half` |

The run name is built from the method, the training form, the learning rate, the seed and `run_tag`. When you change
anything else, also give a new `run_tag`, or the script finds the old run and skips the training.

### 3. Evaluate with the description question (about 8 minutes)

```bash
CFG=configs/llava/umu_npo_rt_main.yaml
python scripts/mech_umu_desc_leak.py --config $CFG --run-id $RUN --step 0       # the original model, as reference
python scripts/mech_umu_desc_leak.py --config $CFG --run-id $RUN --step 300 \
    --ref $VLMU_ROOT/results/llava/mech_umu/$RUN/step0/desc_leak/summary.json
```

The person is described by their other attributes, without the name. Our run: 0.18 by name, 0.90 by description.

### 4. Find where the forgetting is (about 1 minute)

```bash
python scripts/mech_umu_answer_level.py --config $CFG --run-id $RUN --step 300 --form txt
```

The script answers the forget facts several times, with the adapter switched on or off at chosen token positions.
The last lines of the output give the accuracy in each condition. Our run:

| Condition | Meaning | Accuracy |
|---|---|---|
| `u` | unlearned model | 0.58 |
| `0` | original model | 1.00 |
| `ref_off` | adapter off at the name tokens only | 0.97 |
| `rest_off` | adapter off everywhere except the name tokens | 0.61 |
| `ref_only` | adapter on at the name tokens only | 0.73 |

For a model unlearned with portraits use `--form img`; the image tokens then take the place of the name tokens.

The other tests take the same arguments (`--config $CFG --run-id $RUN --step 300`):

| Script | Question |
|---|---|
| `mech_umu_answer_level.py` | Where is the forgetting? Adapter on or off by token position |
| `mech_umu_name_swap.py` | Do the name-token activations carry it? They are copied between the original and the unlearned model, in both directions |
| `mech_umu_name_what.py` | What does the model answer once the name is changed, compared with an invented name? |
| `mech_umu_name_common.py` | Is the change at the name shared by all forget people? |
| `mech_umu_delta_what.py` | What do the unlearned models say, and what is the change at the name made of? |
| `mech_umu_joint_prompt.py` | With the name and the portrait in one prompt, which of the two blocks the answer? (models unlearned with `modality=mix`) |
| `mech_umu_desc_leak.py` | Does the model answer a description without the name? |
| `mech_umu_grad_where.py` | Where do the two losses ask for a change at the first training step? (no `--step`) |

Each script writes `summary.json`, the generated answers (`items.jsonl`) and a log to
`$VLMU_ROOT/results/<model>/mech_umu/<run>/step<N>/<test>/`. Each takes one to five minutes. Most of them accept
`--max-facts 16`, which runs a few facts only and writes to a separate `<test>_smoke` folder.

### 5. Tables and figures

These read the saved outputs of the runs listed inside each script, so they need all of those runs:

```bash
python analysis/report_figures.py        # report/figures/mech_matrix.png, mech_answer_level.png
python analysis/two_patches.py           # report/figures/two_patches.png
python analysis/retain_curves.py         # report/figures/retain_curves.png
python analysis/same_person_retain.py    # table: held-out attributes
python analysis/name_convergence.py      # table: activation copying and the answer-option floor
```

### The second model (Qwen2-VL-7B)

No Qwen model that knows the UMU people is published, so the first command fine-tunes one. After that, the commands
are the same with the Qwen config and two extra settings:

```bash
python scripts/finetune_umu_vanilla.py --config configs/qwen2vl7b/umu_vanilla_r128.yaml
QWEN="--config configs/qwen2vl7b/umu_npo_rt.yaml --set umu.ckpt=$VLMU_ROOT/models/qwen2vl7b_umu_vanilla_r128"
python scripts/unlearn_umu.py $QWEN run_tag=r128
python scripts/mech_umu_answer_level.py $QWEN --run-id umu_npo_rt_txt_lr2e-04_s0_r128 --step 190 --form txt
```
