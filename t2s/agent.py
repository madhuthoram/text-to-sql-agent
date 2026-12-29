"""The agent: write SQL, run it, repair it, vote, and measure how sure it is."""

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .db import QueryError, run

SYSTEM = (
    "You are a careful data analyst. Write ONE SQLite query that answers the question, using only the tables below.\n"
    "Return only the columns the question asks for, in the order it asks. Quote names that contain spaces.\n"
    "Reply with the query inside ```sql ... ``` and nothing else.\n\n"
)


def prefix(schema):
    return f"<|im_start|>system\n{SYSTEM}{schema}<|im_end|>\n<|im_start|>user\n"


def ask(question, hint="", values=""):
    hint = f"\nHint: {hint}" if hint else ""
    return f"Question: {question}{hint}{values}<|im_end|>\n<|im_start|>assistant\n"


def fix(prompt, sql, error):
    return (f"{prompt}```sql\n{sql}\n```<|im_end|>\n<|im_start|>user\n"
            f"SQLite says: {error}\nFix the query.<|im_end|>\n<|im_start|>assistant\n")


def extract_sql(text):
    found = re.search(r"```(?:sqlite|sql)?\s*(.*?)(?:```|$)", text, re.S | re.I)
    return (found.group(1) if found else text).strip().rstrip(";").strip()


class Direct:
    """How to talk to a model that writes the query at once. (See arctic.py for one that thinks first.)"""
    longest, marker = 320, None
    prefix, ask, read, fix = map(staticmethod, (prefix, ask, extract_sql, fix))


def _plain(value):
    """a / b * 100 and a * 100 / b differ in the 16th digit. That is not a different answer."""
    if isinstance(value, float) and math.isfinite(value):
        value = float(f"{value:.9g}")
        return int(value) if value.is_integer() and abs(value) < 1e15 else value
    return value


def same(rows):
    """Two queries agree if they return the same set of rows, looking at 9 digits of a number."""
    return frozenset(tuple(map(_plain, row)) for row in rows)


def same_copies(rows):
    """Stricter: every row must also come up the same number of times."""
    return Counter(tuple(map(_plain, row)) for row in rows)


def preview(rows, limit=5):
    lines = [str(r)[:200] for r in rows[:limit]]
    more = f"\n... {len(rows)} rows in total" if len(rows) > limit else ""
    return ("\n".join(lines) or "(no rows)") + more


@dataclass
class Answer:
    sql: str = ""
    rows: list | None = None
    error: str = ""
    signals: dict = field(default_factory=dict)  # what the confidence is built from
    candidates: list = field(default_factory=list)
    tries: list = field(default_factory=list)  # every attempt: (sql, rows, error, average, lowest)
    groups: list = field(default_factory=list)  # the different answers, most votes first: dict(sql, rows, votes, check, ...)


class Agent:
    def __init__(self, llm, samples=8, repairs=2, seconds=10.0, style=Direct, checks=1):
        """checks = how many of the different answers the model looks at again."""
        self.llm, self.samples, self.repairs, self.seconds = llm, samples, repairs, seconds
        self.style, self.checks = style, checks
        self.hidden = None  # a column the database must refuse to read (used in tests of "impossible" questions)

    def _try(self, path, sql):
        try:
            return run(path, sql, self.seconds, hidden=self.hidden), ""
        except QueryError as error:
            return None, str(error)

    def answer(self, path, schema, question, hint="", values=""):
        head, prompt = self.style.prefix(schema), self.style.ask(question, hint, values)
        write = lambda text, samples=0: self.llm.write(head, text, samples, max_tokens=self.style.longest, marker=self.style.marker)
        written = write(prompt, self.samples)
        tries = {}  # do not run the same text twice
        candidates = []
        for text, average, lowest in written:
            sql = self.style.read(text)
            if sql not in tries:
                tries[sql] = self._try(path, sql)
            candidates.append((sql, *tries[sql], average, lowest))

        before = list(candidates)  # as written, before any repair
        best_sql, rows, error, average, lowest = candidates[0]
        repaired = 0
        while rows is None and repaired < self.repairs:
            repaired += 1
            text, average, lowest = write(self.style.fix(prompt, best_sql, error))[0]
            best_sql = self.style.read(text)
            rows, error = self._try(path, best_sql)
        first = (best_sql, rows, error, average, lowest)
        candidates[0] = first

        # Vote: candidates that return the same rows support each other.
        votes = Counter(same(c[1]) for c in candidates if c[1] is not None)
        if not votes:
            return Answer(best_sql, None, error, {"works": 0.0}, [c[0] for c in candidates], before)
        top = max(votes.values())
        # On a tie prefer the first answer, the model's own best guess.
        winner = next(c for c in candidates if c[1] is not None and votes[same(c[1])] == top)
        sql, rows, _, average, lowest = winner

        def look_again(sql, rows):
            return self.llm.chance_of_yes(head, (
                f"Question: {question}" + (f"\nHint: {hint}" if hint else "") + values +
                f"\n\nProposed query:\n```sql\n{sql}\n```\nIt returned:\n{preview(rows)}\n\n"
                "Does this query answer the question exactly? Reply Yes or No.<|im_end|>\n<|im_start|>assistant\n"))

        total, groups = len(candidates), []
        for key, count in sorted(votes.items(), key=lambda kv: (same(winner[1]) != kv[0], -kv[1]))[:self.checks]:
            members = [c for c in candidates if c[1] is not None and same(c[1]) == key]
            s, r, _, a, low = members[0]
            groups.append(dict(sql=s, rows=r, votes=count / total, check=look_again(s, r), first=float(same(r) == same(first[1])) if first[1] is not None else 0.0,
                               average_logprob=max(m[3] for m in members), lowest_logprob=max(m[4] for m in members), sql_length=len(s) / 100,
                               no_rows=float(not r or all(v is None for row in r for v in row))))
        check = groups[0]["check"]
        signals = {
            "works": 1.0,
            "agreement": top / total,
            "different_answers": len(votes) / total,
            "broken_share": sum(c[1] is None for c in candidates) / total,
            "self_check": check,
            "average_logprob": average,
            "lowest_logprob": lowest,
            "no_rows": float(not rows or all(v is None for r in rows for v in r)),
            "repaired": float(repaired > 0),
            "sql_length": len(sql) / 100,
        }
        return Answer(sql, rows, "", signals, [c[0] for c in candidates], before, groups)
