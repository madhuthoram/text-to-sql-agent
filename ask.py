"""Ask a question about any SQLite file.

    python ask.py shop.sqlite "Which city sold the most in November?"
    python ask.py shop.sqlite "..." --hint "a sale counts on the day it was paid" --allow 0.1

--allow is the share of given answers that may be wrong: 0.3, 0.2 or 0.1. The lower
it is, the more often the agent says "I am not sure". The thresholds were set on the
benchmark, so on your own data treat them as a guide, not as a promise.
"""

import argparse
import sqlite3
import sys
from pathlib import Path

from t2s.agent import preview
from t2s.service import SAVED, Service, second_model


def as_text(a):
    """What to print. When it is not sure, it shows the different answers it was torn between."""
    if not a["readings"]:
        return a["error"]
    rows = lambda r, limit: preview([tuple(x) for x in r["rows"]], limit) + (f" (and {r['more']} more)" if r["more"] else "")
    best = a["readings"][0]
    if a["sure"]:
        return f"{rows(best, 20)}\n\nHow sure: {best['chance']:.0%}\nQuery: {best['sql']}"
    text = [f"I am not sure ({best['chance']:.0%}). Please check before you use this."]
    if a["ask_back"]:
        text.append("\n{question}\n  A: {a}\n  B: {b}\nAsk again with your choice in --hint.".format(**a["ask_back"]))
    text += [f"\nReading {name} ({r['chance']:.0%}):\n{rows(r, 5)}\nQuery: {r['sql']}" for name, r in zip("ABC", a["readings"])]
    return "\n".join(text)


def prepare(database, one):
    """The agent for this file, or a message why not."""
    if not Path(database).is_file():
        sys.exit(f"no such file: {database}")
    if not SAVED.exists():
        sys.exit("results/v2/picker.json is missing: run evaluate_v2.py first")
    if not one and not second_model().exists():
        print("The second model is not on this computer, so the first one works alone. The README says how to add it.", file=sys.stderr)
        one = True
    try:
        return Service(database, both=not one)
    except (sqlite3.DatabaseError, ValueError) as error:
        sys.exit(f"cannot read {database}: {error}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("database")
    p.add_argument("question")
    p.add_argument("--hint", default="")
    p.add_argument("--allow", choices=["0.3", "0.2", "0.1"], default="0.2")
    p.add_argument("--one", action="store_true", help="use only the first model: faster, but less often right")
    a = p.parse_args()
    service = prepare(a.database, a.one)
    try:
        reply = service.ask(a.question, a.hint, a.allow)
    except ValueError as error:
        sys.exit(str(error))
    print(as_text(reply))
    sys.exit(0 if reply["sure"] else 2)


if __name__ == "__main__":
    main()
