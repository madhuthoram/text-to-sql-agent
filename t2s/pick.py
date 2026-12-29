"""Choose among the different answers of one or two models, and say how sure we are, in one step.

Every different answer gets a chance of being right, from plain logistic regression (confidence.py). The best one wins, and its
chance is the confidence. Answers that both models gave are recognised by their rows."""

import numpy as np

from .confidence import Confidence

ONE = ["votes", "check", "average_logprob", "lowest_logprob", "sql_length", "first", "answers", "broken"]
TWO = [f"{n}_{m}" for m in "ab" for n in ("votes", "check", "average_logprob", "first")] + ["both", "sql_length", "answers", "broken"]


def options(row):
    """One entry for every different answer of one model."""
    s = row["signals"]
    if not row["groups"]:
        return []
    return [g | dict(works=1.0, answers=s["different_answers"], broken=s["broken_share"]) for g in row["groups"]]


def options_of_two(a, b):
    """The same for two models that were asked the same question."""
    found = {}
    for name, row in (("a", a), ("b", b)):
        for g in row["groups"]:
            o = found.setdefault(g["rows"], dict(rows=g["rows"], sql=g["sql"], correct=g.get("correct"), sql_length=g["sql_length"], no_rows=g["no_rows"], works=1.0))
            o |= {f"votes_{name}": g["votes"], f"check_{name}": g["check"], f"average_logprob_{name}": g["average_logprob"], f"first_{name}": g["first"]}
    for o in found.values():
        o["both"] = float("votes_a" in o and "votes_b" in o)
        for m in "ab":  # an answer this model never gave
            for k, v in (("votes", 0.0), ("check", 0.0), ("average_logprob", -1.0), ("first", 0.0)):
                o.setdefault(f"{k}_{m}", v)
        o["answers"] = len(found) / 8
        o["broken"] = (a["signals"].get("broken_share", 1.0) + b["signals"].get("broken_share", 1.0)) / 2
    return list(found.values())


class Picker:
    def __init__(self, names=ONE, penalty=1.0):
        self.model = Confidence(names, penalty)

    def fit(self, questions):
        """questions: a list of option lists, every option with `correct`."""
        flat = [o for q in questions for o in q]
        self.model.fit(flat, [o["correct"] for o in flat])
        return self

    def pick(self, question):
        """(the best option or None, its chance of being right)"""
        if not question:
            return None, 0.0
        chances = self.model.predict(question)
        best = int(np.argmax(chances))
        return question[best], float(chances[best])


def pick_unseen(questions, groups, names=ONE):
    """Every database is judged by a picker that never saw a question about it. Returns (right, confidence)."""
    groups = np.asarray(groups)
    right, sure = np.zeros(len(questions), bool), np.zeros(len(questions))
    for g in np.unique(groups):
        p = Picker(names).fit([q for q, x in zip(questions, groups) if x != g])
        for i in np.flatnonzero(groups == g):
            best, sure[i] = p.pick(questions[i])
            right[i] = bool(best and best["correct"])
    return right, sure
