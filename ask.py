"""Ask a question about any SQLite file.

    python ask.py shop.sqlite "Which city sold the most in November?"
    python ask.py shop.sqlite "..." --hint "a sale counts on the day it was paid" --allow 0.1

--allow is the share of given answers that may be wrong: 0.3, 0.2 or 0.1. The lower
it is, the more often the agent says "I am not sure". The thresholds were set on the
benchmark, so on your own data treat them as a guide, not as a promise.
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from t2s.agent import Agent, preview, same
from t2s.confidence import Confidence
from t2s.db import describe

SAVED = Path(__file__).parent / "results" / "confidence.json"
MOST_TOKENS = 24_000  # the model can read 32,000, and needs room for the question and the answer


def reply(answer, confidence, threshold):
    """The text to show, and whether the agent dares to answer."""
    if answer.rows is None:
        return False, f"I could not write a query that runs. The last error was: {answer.error}"
    if confidence >= threshold:
        return True, f"{preview(answer.rows, 20)}\n\nHow sure: {confidence:.0%}\nQuery: {answer.sql}"
    text = [f"I am not sure ({confidence:.0%}). Please check before you use this."]
    # Show the different answers it was torn between, most supported first.
    groups = {}
    for sql, rows, *_ in answer.tries:
        if rows is not None:
            groups.setdefault(same(rows), []).append((sql, rows))
    groups.setdefault(same(answer.rows), []).append((answer.sql, answer.rows))
    for found in sorted(groups.values(), key=len, reverse=True)[:3]:
        sql, rows = found[0]
        text.append(f"\nOne reading:\n{preview(rows)}\nQuery: {sql}")
    return False, "\n".join(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("database")
    p.add_argument("question")
    p.add_argument("--hint", default="")
    p.add_argument("--allow", choices=["0.3", "0.2", "0.1"], default="0.2")
    a = p.parse_args()
    if not Path(a.database).is_file():
        sys.exit(f"no such file: {a.database}")
    if not SAVED.exists():
        sys.exit("results/confidence.json is missing: run evaluate.py first")
    saved = json.loads(SAVED.read_text())
    try:
        schema = describe(a.database)
    except sqlite3.DatabaseError as error:
        sys.exit(f"cannot read {a.database}: {error}")
    if not schema:
        sys.exit(f"{a.database} has no tables")
    from t2s.llm import LLM

    llm = LLM()
    if (size := llm.count(schema)) > MOST_TOKENS:
        sys.exit(f"the tables are too many to show to the model ({size} tokens, limit {MOST_TOKENS})")
    answer = Agent(llm).answer(a.database, schema, a.question, a.hint)
    confidence = float(Confidence.load(saved).predict([answer.signals])[0])
    sure, text = reply(answer, confidence, saved["thresholds"][a.allow])
    print(text)
    sys.exit(0 if sure else 2)


if __name__ == "__main__":
    main()
