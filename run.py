"""Ask every benchmark question and save what happened. Safe to stop and restart.

python run.py --out results/answers.jsonl
python run.py --out results/hidden.jsonl --hide --limit 150      (a needed column is missing)
python run.py --out results/control.jsonl --control --limit 150  (same questions and hints, column back)
"""

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import sqlglot
from sqlglot import exp

from t2s.agent import Agent, Direct, same, same_copies
from t2s.db import QueryError, connect, describe, quote, run

DBS = Path("data/bird_dev/dev_20240627/dev_databases")
FIXED = Path("data/corrected/repo/data")


def questions():
    fixed = json.loads((FIXED / "arcwise_plat_full_with_diff.json").read_text())
    first = {str(q["question_id"]): q for q in json.loads((DBS.parent / "dev.json").read_text())}
    for q in fixed:
        q["first_SQL"] = first[str(q["question_id"])]["SQL"]
        q["difficulty"] = first[str(q["question_id"])]["difficulty"]
        q["text_changed"] = any((q[k] or "") != (first[str(q["question_id"])][k] or "") for k in ("question", "evidence"))
    return sorted(fixed, key=lambda q: (q["db_id"], int(q["question_id"])))


def practice(count=215, seed=1):
    """Questions that the final test does not contain, with the same mix of difficulty. Their answer key is the original one."""
    test = questions()
    every = json.loads((DBS.parent / "dev.json").read_text())
    ids = {str(q["question_id"]) for q in test}
    words = lambda text: set(re.findall(r"\w+", text.lower()))
    seen = [(q["db_id"], words(q["question"])) for q in test] + [(q["db_id"], words(q["question"])) for q in every if str(q["question_id"]) in ids]
    copy = lambda q: any(db == q["db_id"] and len(words(q["question"]) & w) > 0.8 * len(words(q["question"]) | w) for db, w in seen)
    rest = [q for q in every if str(q["question_id"]) not in ids and not copy(q)]
    out = []
    for level, share in (("simple", 0.3), ("moderate", 0.5), ("challenging", 0.2)):
        out += random.Random(seed).sample([q for q in rest if q["difficulty"] == level], round(share * count))
    for q in out:
        q.update(question_id=str(q["question_id"]), first_SQL=q["SQL"], text_changed=False)
    return sorted(out, key=lambda q: (q["db_id"], int(q["question_id"])))


def fingerprint(rows):
    """A short code that is equal for equal sets of rows."""
    return hashlib.sha1("\n".join(sorted(map(repr, rows))).encode("utf-8", "replace")).hexdigest()[:12]


def rows_of(path, sql, hidden=None):
    try:
        return run(path, sql, seconds=180, hidden=hidden)  # a few official queries need a minute
    except QueryError:
        return None


def equal(mine, gold, rule=same):
    return mine is not None and gold is not None and rule(mine) == rule(gold)


def column_to_hide(path, sql, rng):
    """A column the correct query needs and that exists in only one table."""
    conn = connect(path)
    owners = {}
    for t, in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'"):
        names = [c for _, c, *_ in conn.execute(f"PRAGMA table_info({quote(t)})")]
        for c in names:
            owners.setdefault(c.lower(), []).append((t, c) if len(names) > 1 else None)
    linked = {c.lower() for t, in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
              for row in conn.execute(f"PRAGMA foreign_key_list({quote(t)})") for c in (row[3], row[4]) if c}
    conn.close()
    used = {c.name.lower() for c in sqlglot.parse_one(sql, read="sqlite").find_all(exp.Column)}
    options = sorted(owners[c][0] for c in used - linked if len(owners.get(c, [])) == 1 and owners[c][0])
    return rng.choice(options) if options else None


def without_mentions(hint, column):
    """Drop the parts of a hint that name the column. Otherwise the model simply asks for it,
    gets an error, and refusing is too easy. A real user does not know the column is missing."""
    return ";".join(part for part in hint.split(";") if column.lower() not in part.lower()).strip()


def finished(path):
    """Questions already answered. A last line that was cut off by a crash is removed and asked again."""
    if not path.exists():
        return set()
    text = path.read_bytes()
    whole = text[:text.rfind(b"\n") + 1]
    if whole != text:
        path.write_bytes(whole)
    return {json.loads(line)["id"] for line in whole.splitlines()}


def judge(rows, q, path):
    """Compare our rows with the corrected and with the original official query, in several ways."""
    gold, first_gold = rows_of(path, q["SQL"]), rows_of(path, q["first_SQL"])
    return gold, dict(
        gold_works=gold is not None, text_changed=q["text_changed"],
        correct=equal(rows, gold),
        correct_old_labels=equal(rows, first_gold),
        # Stricter: a row that appears twice must appear twice.
        correct_copies=equal(rows, gold, same_copies),
        # The benchmark's own rule: every digit must be the same.
        correct_exact=equal(rows, gold, frozenset),
        correct_exact_old_labels=equal(rows, first_gold, frozenset))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--set", choices=["test", "practice"], default="test")
    p.add_argument("--model", choices=["coder", "arctic"], default="coder")
    p.add_argument("--values", action="store_true", help="show stored values that match words of the question")
    p.add_argument("--checks", type=int, default=1, help="how many of its different answers the agent looks at again")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--limit", type=int)
    p.add_argument("--hide", action="store_true", help="remove a column that the question needs")
    p.add_argument("--control", action="store_true", help="shorten the hint as --hide does, but keep the column")
    p.add_argument("--minutes", type=float, default=1e9, help="stop politely after this long")
    a = p.parse_args()
    from t2s.llm import LLM, MODEL
    from t2s.values import Values, note

    todo = questions() if a.set == "test" else practice()
    if a.limit:
        random.Random(0).shuffle(todo)
        todo = sorted(todo[:a.limit], key=lambda q: q["db_id"])
    out = Path(a.out)
    done = finished(out)
    todo = [q for q in todo if q["question_id"] not in done]
    name, style, tables = MODEL, Direct, describe
    if a.model == "arctic":
        from t2s.arctic import MODEL as name, Thinking as style, tables
    agent, began, stored = Agent(LLM(name), samples=a.samples, style=style, checks=a.checks), time.time(), (None, None)
    with out.open("a") as f:
        for i, q in enumerate(todo):
            if time.time() - began > a.minutes * 60:
                break
            path = DBS / q["db_id"] / f"{q['db_id']}.sqlite"
            hint, hidden, extra = q["evidence"] or "", None, {}
            if a.hide or a.control:
                try:
                    hidden = column_to_hide(path, q["SQL"], random.Random(int(q["question_id"])))
                except sqlglot.errors.SqlglotError:
                    pass
                # The official query must really fail without the column.
                if not hidden or rows_of(path, q["SQL"], hidden) is not None:
                    continue
                full, hint = hint.strip(), without_mentions(hint, hidden[1])
                extra = dict(hidden=hidden, hint=hint, named=hidden[1].lower() in q["question"].lower())
                if a.control:
                    if hint == full:
                        continue  # the normal run already asked exactly this
                    hidden = None
            schema = tables(path, FIXED / "schemas" / q["db_id"] / "database_description", hidden)
            t = time.time()
            agent.hidden, extra_text = hidden, ""
            if a.values:
                if stored[0] != (path, hidden):
                    stored = (path, hidden), Values(path, hidden)
                extra_text = note(stored[1].matches(f"{q['question']} {hint}"))
            answer = agent.answer(path, schema, q["question"], hint, extra_text)
            seconds = time.time() - t
            gold, verdict = judge(answer.rows, q, path)
            row = dict(id=q["question_id"], db=q["db_id"], difficulty=q["difficulty"], sql=answer.sql,
                       error=answer.error, signals=answer.signals, candidates=answer.candidates, seconds=round(seconds, 1),
                       **extra, **verdict, correct_first=equal(rows_of(path, answer.candidates[0]), gold),
                       # Kept so that other settings can be compared later without asking the model again.
                       tries=[dict(sql=sql, error=error[:200], average=round(average, 4), lowest=round(lowest, 4),
                                   rows=None if rows is None else fingerprint(same(rows)),
                                   correct=equal(rows, gold))
                              for sql, rows, error, average, lowest in answer.tries],
                       groups=[g | dict(rows=fingerprint(same(g["rows"])), correct=equal(g["rows"], gold)) for g in answer.groups],
                       values=extra_text)
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"{i + 1}/{len(todo)} {(time.time() - began) / (i + 1):.1f}s each", flush=True)


if __name__ == "__main__":
    main()
