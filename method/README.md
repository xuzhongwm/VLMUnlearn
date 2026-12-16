# CFU: counterfactual unlearning with two teachers

Code and result files for Sections 7 and 8 of `report/final_report.tex`
(`report/method_experiments.tex`): the unlearning method built on the mechanism findings, and
its experiments on UMU-Bench, LLaVA-1.5-7B, forget 5%.

This is the research code as it was run, not a packaged library. The folders keep their
original names because the scripts find each other by relative path.

## What is where

| path | content |
|---|---|
| `cfu/runtime.py` | questions in the three input forms, the adapter (rank 16, layers 10/16/22/28, `v_proj` and `down_proj`), answer scores, the two teachers, the token-level KL |
| `cfu/acquire.py` | downloads and verifies the forget teacher, the public `llava-hf/llava-1.5-7b-hf` |
| `cfu/fit.py`, `controller.py`, `trust.py`, `protocol.json` | stage 0: constrained steps with forward checks |
| `cfu_choice/train.py` | **the loss of the paper** (`update_question`) and stage 1 (arm `b` = retain weight x4, arm `a` = x1) |
| `cfu_choice/bank.py` | builds the option, fill-in and open questions and the same-value retain pairing |
| `cfu_dialogue/fit.py` | stage 2 (`ordinary5`, the reported model) and the cross-turn hint variant (`dialogue5`) |
| `cfu_dialogue/challenge.py`, `score_dialogues.py`, `replay.py` | three-turn dialogue check |
| `cfu_binding/experiment.py`, `triples.py` | pairing-loss variants and the two-person / three-person pairing probe |
| `cfu_revive/revive.py` | the hold test: the same retain-only fine-tuning for the CFU model (S), the original model (K) and the never-taught model (F) |
| `arme_umu/common.py`, `arme_umu/probes.py`, `umu_compete/setup_run.py`, `tokenizer_compat.py` | data loading, model loading, the reader used by all of the above |

## Results

| file | numbers in the paper |
|---|---|
| `cfu/RESULTS.txt`, `cfu/scores.json` | stage 0: UC 82.25, UT 49.01; published baselines |
| `cfu_choice/RESULTS.txt`, `cfu_choice/scores.json` | stage 1: UC 48.35 / UT 49.45 (x4), 37.35 / 45.16 (x1) |
| `cfu_dialogue/RESULTS.txt`, `cfu_dialogue/scores.json` | reported model: UC 21.94, UT 48.68; scores by task; meaning check 42/100; dialogue 11/98; repetition 42/300; held-out retain 69/86 |
| `cfu_binding/RESULTS.txt`, `cfu_binding/scores.json` | variants (17.86 / 47.28 and others); pairing probe 92/112 and 108/112 against 64 and 68 for the never-taught model |

The result texts are in Chinese. The hold test (S 1->25 and 11->53, F 2->8 and 0->6, K 98->98
and 139->138, of 149) was run with `cfu_revive/revive.py`; its per-question output is not in
this folder yet.

## Trained CFU adapter

The [ordinary5 checkpoint](cfu_dialogue/runs/ordinary5/updates.pt) contains the
final rank-16 adapter from the two-teacher run on UMU-Bench (5% forget split,
UC 21.94, UT 48.68). Load it on top of [chengyewang/llava_smu_ft](https://huggingface.co/chengyewang/llava_smu_ft)
using [`install`](cfu_dialogue/core.py) and the repository's `rt.Adapter`.
The file contains only the adapter tensors and their scales. The two teachers
are needed for training only.

The SHA-256 of `updates.pt` is `bd5986fab0ff08ab340829e3e9216ecf2be039600d3f2e4a5184892379d905bd`.
The `S` arm in [the hold test](cfu_revive/revive.py) reads this file directly.
Skip the training commands below when using the released checkpoint.
Rerunning stage 2 in the same directory overwrites the file.

## Running

Data: put the UMU-Bench parquet files (`forget_5.parquet`, `retain_95.parquet`, ...) in
`arme_umu/data/`. Models: the benchmark's fine-tuned LLaVA (`chengyewang/llava_smu_ft`) where
`arme_umu/common.py` expects it, and the public base through `python cfu/acquire.py`.

```
python cfu_choice/train.py b          # stage 1, from the stage-0 adapter
python -c "import sys; sys.path.insert(0,'cfu_dialogue'); import fit; fit.run('ordinary5')"   # stage 2
python cfu_revive/revive.py S         # hold test; also K and F
```

Not included: the launchers for our GPU server, the copy of the benchmark's `eval.py`
(https://github.com/QDRhhhh/UMU-bench/blob/main/eval.py) that `cfu/report_results.py` reads as
`cfu/official_eval.py`, the generation harness that the `evaluate.py` and `report.py` scripts
import, per-question model outputs, and intermediate or alternative adapter weights.

## Limits

One model, one split, one training seed. The baselines in the paper's table are quoted from the
benchmark paper and were not retrained. See the Limits section of the report.
