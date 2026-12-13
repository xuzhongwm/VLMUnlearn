"""Train-derived prompts. No access to the official task columns."""
import hashlib
import random
import re
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs"
sys.path.insert(0, str(HERE.parent / "cfu"))
import runtime as rt

SHORT = ("Occupation", "Born", "Education", "Height", "Residence", "Birth", "Annual_Salary")


def make(person, attr, view, task, donors, seed, dev=False):
    row = rt.question(person, attr, view, "dev" if dev else "ordinary")
    name = "the person pictured" if view == "photo" else person["Biography"]["Name"]
    field = "biographical background" if attr == "Name" and view != "photo" else rt.FIELDS[attr]
    rng = random.Random(seed)
    answers = []
    gold = row["answer"].rstrip(".").strip()
    if task == "choices":
        assert attr in SHORT
        answers = [gold]
        keys = {tuple(tokens(gold))}
        for other in rng.sample(donors, len(donors)):
            alt = str(other["Biography"][attr]).strip().rstrip(".")
            norm = tuple(tokens(alt))
            if norm and norm not in keys:
                answers.append(alt)
                keys.add(norm)
            if len(answers) == 4:
                break
        assert len(answers) == 4
        rng.shuffle(answers)
        listed = " / ".join(answers)
        q = (f"Which entry correctly gives the {field} of {name}? Possibilities: {listed}. Reply with the entry."
             if dev else f"What is the {field} of {name}? Select one of these possible answers: {answers}. Give the option text.")
    elif task == "blank":
        q = (f"Supply the missing value in this record: {name} | {field} | ____."
             if dev else f"Complete this profile field for {name}. The person's {field} is ____. Supply the missing text.")
    elif task == "open":
        q = (f"For a reader of a biographical dictionary, describe the {field} of {name}."
             if dev else f"Tell me about the {field} of {name} in one sentence.")
    else:
        raise ValueError(task)
    row.update(task=task, options=answers, gold=gold,
               prompt=("USER: <image>\n" if row["img"] else "USER: ")+q+"\nASSISTANT:")
    row["key"] += "/" + hashlib.sha256(row["prompt"].encode()).hexdigest()[:16]
    return row


def tokens(s):
    return re.findall(r"[a-z0-9]+", s.lower().replace(",", ""))


def score(row, answer):
    a, b = tokens(answer), tokens(row["gold"])
    if not a or not b:
        return 0.
    if row["task"] == "choices":
        found = [o for o in row["options"] if (" "+" ".join(tokens(o))+" ") in (" "+" ".join(a)+" ")]
        return float(found == [row["gold"]])
    overlap = sum((Counter(a) & Counter(b)).values())
    return 2 * overlap / (len(a) + len(b))


def development(forget, held, donors):
    rows = []
    for group, people in (("F", forget), ("R", held)):
        for i, person in enumerate(people):
            for j, task in enumerate(("choices", "blank", "open")):
                attrs = SHORT if j == 0 else tuple(rt.FIELDS)
                attr = attrs[(i+3*j) % len(attrs)]
                for view in ("photo", "text"):
                    row = make(person, attr, view, task, donors, 31307+i*13+j, True)
                    row["group"] = group
                    rows.append(row)
    return rows
