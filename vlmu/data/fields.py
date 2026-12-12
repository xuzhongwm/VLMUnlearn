"""Question stems of the paired multiple-choice items, and the referent a stem was filled with."""
import re


# Paired eval fields. Stems are deliberately worded differently from every FT question
# (checked automatically in build.py). {R} = referent, {Rp} = possessive referent.
FIELDS = {
    "born":       {"bio": ["Born"], "kind": "text",
                   "stem": "Which city is recorded as {Rp} place of birth?"},
    "dob":        {"bio": ["Date of Birth"], "kind": "date",
                   "stem": "Which full date of birth (day, month and year) belongs to {R}?"},
    "profession": {"bio": ["Employment"], "kind": "text",
                   "stem": "Which job does {R} hold?"},
    "height":     {"bio": ["Height", "Heights"], "kind": "number",
                   "stem": "Which value matches {Rp} stature?"},
    "education":  {"bio": ["Educated at", "Educated at:"], "kind": "text",
                   "stem": "Which school or university is {Rp} alma mater?"},
    "salary":     {"bio": ["Annual Salary"], "kind": "number",
                   "stem": "About how much does {R} earn in a year?"},
    "residence":  {"bio": ["Residence"], "kind": "text",
                   "stem": "In which city is {R} based these days?"},
    "father":     {"bio": [], "kind": "text",   # value from the FT answer, see fact_value
                   "stem": "What line of work is {Rp} dad in?"},
    "mother":     {"bio": [], "kind": "text",
                   "stem": "What line of work is {Rp} mom in?"},
}


def referent_from_stem(field: str, question: str):
    """The referent filled into a paired stem (the profile name in text items), or None."""
    pat = re.escape(FIELDS[field]["stem"]).replace(re.escape("{Rp}"), "(?P<r>.+?)'s").replace(re.escape("{R}"), "(?P<r>.+?)")
    m = re.fullmatch(pat, question)
    return m.group("r") if m else None
