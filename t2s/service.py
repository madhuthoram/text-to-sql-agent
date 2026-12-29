"""Everything between a question and the reply that a person sees. Used by ask.py and by the web page."""

import json
import time
from pathlib import Path

from .agent import Agent, Direct, same
from .clarify import ask_back, only_the_columns_differ
from .db import connect, describe
from .pick import Picker, options, options_of_two

HERE = Path(__file__).resolve().parent.parent
SAVED = HERE / "results" / "v2" / "picker.json"
SHOWN = 50  # rows
MOST_TOKENS = 24_000  # the models can read 32,000, and need room for the question and the answer
ROOM_FOR_BOTH = 24  # GB of memory; with less, the two models take turns


def second_model():
    from .arctic import MODEL
    return HERE / MODEL


class Models:
    """Loads a model when it is needed. On a small computer only one stays in memory."""

    def __init__(self, together=None):
        if together is None:
            import os
            together = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30 >= ROOM_FOR_BOTH
        self.together, self.loaded = together, {}

    def load(self, name):
        from .llm import LLM, MODEL
        return LLM(MODEL if name == "coder" else str(second_model()))

    def get(self, name):
        if name not in self.loaded:
            if not self.together:
                self.forget()
            self.loaded[name] = self.load(name)
        return self.loaded[name]

    def forget(self):
        import gc

        import mlx.core as mx
        self.loaded.clear()
        gc.collect()
        mx.clear_cache()


def columns(path, sql):
    """The names of the result columns. The query has already run safely, so this only asks for its shape."""
    conn = connect(path)
    try:
        return [d[0] for d in conn.execute(f"SELECT * FROM (\n{sql}\n) LIMIT 0").description]
    except Exception:
        return []
    finally:
        conn.close()


class Service:
    def __init__(self, path, both=True, models=None, saved=None):
        from .arctic import Thinking, tables
        self.path, self.models = path, models or Models()
        self.names = ["coder", "arctic"] if both else ["coder"]
        self.styles = {"coder": (Direct, describe(path)), "arctic": (Thinking, tables(path) if both else "")}
        if not self.styles["coder"][1]:
            raise ValueError("it has no tables")
        self.saved = (saved or json.loads(SAVED.read_text()))["both" if both else "coder"]
        self.picker = Picker(self.saved["names"])
        self.picker.model = self.picker.model.load(self.saved)
        self.measured = False

    def about(self):
        conn = connect(self.path)
        names = [t for t, in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
        conn.close()
        return dict(database=Path(self.path).name, tables=names, models=len(self.names))

    def answers(self, question, hint):
        """Every different answer as an option for the picker, the real rows of each, and the last error."""
        replies, real, error = {}, {}, ""
        for name in sorted(self.names, key=lambda n: n not in self.models.loaded):  # first the one that is in memory
            style, schema = self.styles[name]
            llm = self.models.get(name)
            if not self.measured and (size := llm.count(style.prefix(schema))) > MOST_TOKENS:
                raise ValueError(f"the tables are too many to show to the model ({size} tokens, limit {MOST_TOKENS})")
            a = Agent(llm, samples=self.saved["samples"][name], style=style, checks=4).answer(self.path, schema, question, hint)
            for g in a.groups:
                real.setdefault(same(g["rows"]), g["rows"])
            error = a.error or error
            replies[name] = dict(signals=a.signals, groups=[g | dict(rows=same(g["rows"])) for g in a.groups])
        self.measured = True
        found = options_of_two(replies["coder"], replies["arctic"]) if len(replies) == 2 else options(replies["coder"])
        return found, real, error

    def show(self, option, rows, chance):
        return dict(sql=option["sql"], chance=round(chance, 3), columns=columns(self.path, option["sql"]), more=max(0, len(rows) - SHOWN),
                    rows=[[v if isinstance(v, (int, float, str, type(None))) else repr(v) for v in row] for row in rows[:SHOWN]])

    def ask(self, question, hint="", allow="0.2"):
        start = time.time()
        found, real, error = self.answers(question, hint)
        out = dict(question=question, sure=False, readings=[], ask_back=None)
        if found:
            ranked = sorted(zip(self.picker.model.predict(found).tolist(), range(len(found))), key=lambda x: (-x[0], x[1]))
            best = [(found[i], real[found[i]["rows"]], chance) for chance, i in ranked[:3]]
            out["readings"] = [self.show(*b) for b in best]
            out["sure"] = best[0][2] >= self.saved["thresholds"][allow]
            if not out["sure"] and len(best) > 1:
                two = [dict(sql=o["sql"], rows=rows, columns=r["columns"]) for (o, rows, _), r in zip(best[:2], out["readings"])]
                out["ask_back"] = only_the_columns_differ(*two) or ask_back(self.models.get("coder"), question, hint, *two)
        else:
            out["error"] = f"I could not write a query that runs. The last error was: {error}"
        out["seconds"] = round(time.time() - start)
        return out
