# Speaker script

Nine minutes, three minutes per speaker, for `findings_report.html`. Each block is one slide, with the time to spend
on it. The text is about 135 words per minute. Slides 19 to 31 are backup and are not presented.

## Part 1 · Leakage — Xin Yu (slides 1–7, 3:00)

**Slides 1–2 · Title and contents (0:20)**

Hello. Our project asks why a vision–language model that was trained to forget a person can still answer questions
about that person. I will show how narrow the forgetting is. Xuzhong will show where it sits inside the model.
Fangzhuo will present a method built on these findings.

**Slide 4 · Three ways to ask (0:45)**

We use UMU-Bench, a set of fictitious people with profiles and portraits. Take one fact: where Samuel Oduro went to
university. The benchmark asks it in two ways. By name, in text only. Or with the portrait and the
words "this person". Earlier benchmarks found that a model unlearned by name still answers from the portrait, and
they call this cross-modal leakage. But a portrait changes two things at once: the modality, and the cue that
identifies the person. So we add a third question. It stays in text, and it replaces the name with a short
description of the person.

**Slide 5 · Unlearn with LoRA (0:30)**

This is how we unlearn. We train a LoRA adapter on the language model. The forget loss, NPO, lowers the probability
of the answers about 50 target people. The retain loss keeps the answers about 200 other people. We use two models,
LLaVA and Qwen, and we only test facts the model answered correctly before.

**Slide 6 · Changing the cue (0:45)**

First we change the cue. Each group of bars is one way of unlearning, and each bar is one way of asking. On the left,
Qwen is unlearned with names. Asked by name, it is correct 3 percent of the time. Asked by portrait, 96 percent. Asked
by our text description, 91 percent. The usual remedy is to unlearn names and portraits together, on the right. Name
and portrait accuracy both fall to about 4 percent, but the description still gets the answer 85 percent of the time.
In LLaVA it is 80 percent. So the leak does not need a change of modality. It happens inside text.

**Slide 7 · Changing the attribute (0:40)**

Second, we keep the name and change the attribute. We unlearn only four fields of each person, such as birthplace and
salary, and hold out the other four. On the targeted fields Qwen falls to 18 percent. On the held-out fields of the
same people, asked with the same names, it is still at 85 percent. So the model has not forgotten the person. The same
name gives a wrong answer for one attribute and a right answer for another. What changes when the model reads that
name? Xuzhong will answer that.

## Part 2 · Mechanism — Xuzhong Wang (slides 8–12, 3:00)

**Slide 9 · One example (0:40)**

Thank you. The unlearned model is the original model plus an adapter. So we can switch the adapter off at single
token positions and leave everything else as it is. Here is one question, token by token. In the first row the
adapter is on everywhere, and the model names the wrong university. In the second row we switch the adapter off at
only the four tokens of the name, and the correct answer comes back. In the third row we switch it off at the other
54 tokens instead, and the answer is still wrong.

**Slide 10 · Name tokens cause unlearning (0:40)**

This holds in eight runs: two models, several seeds, and two unlearning methods. The blue bars are the unlearned
models. The orange bars switch the adapter off at the three or four name tokens only, and accuracy returns to between
88 and 97 percent. The green bars switch it off at all the other prompt tokens, and almost nothing changes. In models
unlearned with portraits, the image tokens play the same role.

**Slide 11 · Patching in both directions (0:40)**

Is the change at the name enough to cause the error? We copy activations between the two models, at the name tokens
only, at every layer. On the left, the original model receives the unlearned model's name activations, and it starts
to forget: Qwen drops from 100 percent to between 35 and 49. On the right, the unlearned model receives the original
name activations, and it answers again, between 86 and 97 percent. So the name states have a causal role, in both
directions.

**Slide 12 · Why the name (1:00)**

Why the name? When whole profiles are in the forget set, the words of a question are the same on both sides of the
loss. The name is the one thing that tells a forget question from a retain question. We test this by changing the
retain set. We unlearn four fields of each person, and then we add that person's other four fields to the retain set.
Now the same names appear in both losses. The orange bars show the adapter active at the name tokens only. With the
expanded retain set, accuracy rises from 73 to 92 percent in Qwen, and from 78 to 94 in LLaVA. The name alone no
longer forgets much. So the choice of retain examples shapes what the adapter keys on. Fangzhuo uses this to design a
method.

## Part 3 · Counterfactual unlearning — Fangzhuo Jin (slides 13–18, 3:00)

**Slide 14 · From findings to design (0:35)**

Thank you. Our method is counterfactual unlearning, or CFU. Each finding becomes one design choice. Forgetting does
not carry over to other cues or fields, so we train on all twelve fields and cycle through name, portrait, and both.
The name alone tells which loss applies, so we pair every forget question with a retain question about another person,
with the same field, cue and format. And lowering an answer without a target leaves shared wrong answers, so each
person gets a reference prediction from a frozen teacher.

**Slide 15 · One CFU step (0:55)**

Here is one training step. On the left are a forget question and its matched retain question. Both people are marine
biologists, so the correct answer is the same. If we simply pushed down "marine biologist", we would hurt the
retained person. In the middle are two frozen teachers. Teacher F is the model before it learned any profile. It shows
how likely the answer would be if the person had never been learned. Teacher K is the model after it learned all
profiles. For the forget person the student follows F. For the retained person it follows K, with four times the
weight. One shared adapter is updated, and at test time no teacher is needed.

**Slide 16 · Results on UMU-Bench (0:45)**

We evaluate on the standard UMU-Bench five percent split with LLaVA: 25 people to forget, 475 retained people, and
153 real people. The forget score should go down, and the utility should stay up. CFU lowers the forget score from 89
to 22. It keeps 48.7 of 51.5 utility points, which is 94.5 percent. The five baselines published with the benchmark
stay above 70 on the forget score, and they lose more utility.

**Slide 17 · Both inputs, every task (0:20)**

The drop is not limited to one input. Forget scores fall for text questions and for portrait questions, on
classification, cloze and generation.

**Slide 18 · Conclusion (0:25)**

To conclude. Leakage follows the cue that identifies the person, not the modality. The update sits at the identifying
tokens, and the retain set decides how much it relies on them. CFU builds on both findings. So far it is tested on
one model and one split. Thank you.
