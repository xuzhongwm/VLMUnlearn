# What we have found so far

Status on 2026-12-01. Numbers, pre-registrations and limits are in `DEVIATIONS.md` under the entry named in each row.

**Setting.** UMU-Bench, fictitious people. Two models, LLaVA-1.5-7B and Qwen2-VL-7B. We unlearn 50 people with a LoRA
adapter trained by NPO plus a retain term (a few checkpoints use GD). "Original model" means the model before
unlearning.

## The main line

**1. Unlearning forgets only the kind of question it was trained on.**
- Unlearned with name questions, the model still answers the same facts from a portrait or from a description.
- After unlearning with names and portraits together, a description still gets the answer (0.85 Qwen, 0.80 LLaVA).
- All 18 name-unlearned runs of the retain-weight study answer by portrait at the end (0.85–0.99).
- Entries: DEV-038, DEV-043, DEV-053, DEV-061.

**2. The edit is at the tokens that refer to the person.**
- Adapter off at the 3–4 name tokens only: accuracy returns to 0.88–0.97 (8 models).
- Adapter on at the name tokens only: accuracy falls from 1.00 to 0.35–0.82. With the adapter on everywhere else, it
  falls by only 0.03–0.12.
- Unlearned with portraits, the image tokens play the same part (Qwen 0.90–0.96 restored, LLaVA 0.79–0.88).
- Entry: DEV-054.

**3. What the adapter does there is a change of the name tokens' activations.**
- Putting the unlearned model's name-token states into the original model, at every layer, gives the same answers as
  the adapter at the name tokens (within 0.04 accuracy, 8 models).
- Without answer options, these states alone cause 77–99% of the forgetting. The original model then answers about as
  well as when it is asked about an invented name (the 6 NPO models; not the 2 GD models).
- The other way round, the original model's name states put into the unlearned model restore 0.86–0.97.
- Entries: DEV-055, DEV-060.

**4. What the changed name does.**
- The model does not refuse. It gives a wrong value of the right type.
- In Qwen the wrong answers of different people fall on one set of values, a different set in each run (for example
  "Museum Curator" and "Barcelona"). A part of the change that is common to all forget people causes this: added alone
  it produces these answers, and without it they mostly disappear.
- In LLaVA this convergence is weak, and the common part does little.
- Qwen's unlearned model also outputs one fixed string; that comes from the adapter at other positions.
- Entries: DEV-056, DEV-057, DEV-060.

**5. Why training puts the edit at the name.**
- At the first training step neither loss points at the name.
- Without a retain term the model breaks for every person and every kind of question.
- With a retain term, the other people first get worse and then recover, and the edit settles at the name as they
  recover (15 of 18 runs).
- A stronger retain term leaves forgetting that the name carries more fully (LLaVA 0.21 → 0.47, Qwen 0.43 → 0.58, means
  of 3 seeds).
- So the edit at the name is what the retain term leaves over, not what the forget loss makes at first.
- Entries: DEV-058, DEV-059, DEV-061. Figure: `proposal/figures/retain_curves.png`.

## One thing about the readout

With the benchmark's four answer options, the original model picks the right option for an invented name about half
of the time (0.54 LLaVA, 0.43 Qwen; chance is 0.25). LLaVA's accuracy after NPO (0.55–0.58) is on that floor. Results
with and without options should be reported apart. Entries: DEV-056, DEV-060.

## Not settled

- Whether the changed names are no longer told apart inside the model, or are still told apart while a common answer
  takes over.
- LLaVA varies a lot between seeds (accuracy by name 0.18–0.71 at one retain weight); its trends hold in the means.
- GD behaves differently from NPO: it forgets less, and the model still finds many of the people.
- Which property of the retain data matters (the same questions with other names) has not been tested.
- For portrait-unlearned models only step 2 is done; the activation tests are missing. For models unlearned with names
  and portraits together, nothing after step 1 is done.
- One benchmark, two models.

## Where things are

| what | where |
|---|---|
| every result, with its pre-registration | `DEVIATIONS.md`, DEV-054 to DEV-061 for the list above |
| adapter on or off by position | `scripts/mech_umu_answer_level.py` |
| name-state transplant | `scripts/mech_umu_name_swap.py` |
| what the changed name does | `scripts/mech_umu_name_what.py`, `scripts/mech_umu_name_common.py` |
| first-step gradients | `scripts/mech_umu_grad_where.py` |
| summaries over checkpoints | `analysis/name_convergence.py`, `analysis/retain_curves.py` |
| the findings as a notebook, with examples, figures and the setup of each experiment | `notebooks/findings.ipynb` |
| earlier write-up (not updated for steps 3 to 5) | `proposal/mechanism.tex` |
