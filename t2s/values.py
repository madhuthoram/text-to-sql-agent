"""Find words of the question in the database, so that the model can use the stored spelling.

"Schools in alameda" -> "schools"."County" = 'Alameda'"""

import re
import sqlite3
from collections import defaultdict

from .db import _columns, connect, quote

LONGEST, MOST_VALUES = 60, 50_000
WORD = re.compile(r"[^\W_]+(?:[.\-'’][^\W_]+)*")
COMMON = set("""a an the of in on at to for from by with and or not is are was were be been has have had do does did what which who whom whose
how many much when where why list show give state find all any each every between more less than most least total number average name names
please calculate among there their its this that these those as per if it only also same other yes no true false""".split())


def plain(text):
    return " ".join(w.lower() for w in WORD.findall(str(text)))


class Values:
    """All short text values of a database, by their plain spelling."""

    def __init__(self, path, hidden=None):
        self.found = defaultdict(list)
        conn = connect(path)
        tables = [t for t, in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
        for table in tables:
            for column, kind, _ in _columns(conn, table):
                if (hidden and (table, column) == tuple(hidden)) or not any(k in kind.upper() for k in ("TEXT", "CHAR", "CLOB")):
                    continue
                try:
                    rows = conn.execute(f"SELECT DISTINCT {quote(column)} FROM {quote(table)} WHERE typeof({quote(column)}) = 'text'"
                                        f" AND length({quote(column)}) BETWEEN 1 AND {LONGEST} LIMIT {MOST_VALUES}").fetchall()
                except sqlite3.Error:
                    continue
                for value, in rows:
                    if key := plain(value):
                        self.found[key].append((table, column, value))
        conn.close()

    def matches(self, text, most=12):
        """[(table, column, stored value)] for the longest pieces of `text` that are stored somewhere."""
        words = [w for w in WORD.findall(text)]
        low, used, out = [w.lower() for w in words], [False] * len(words), []
        for size in range(min(8, len(words)), 0, -1):
            for i in range(len(words) - size + 1):
                if any(used[i:i + size]):
                    continue
                piece = low[i:i + size]
                if size == 1 and (piece[0] in COMMON or len(piece[0]) < 2 or piece[0].isdigit()):
                    continue
                for key in (" ".join(piece), " ".join(piece[:-1] + [piece[-1].removesuffix("'s").removesuffix("s")])):
                    places = self.found.get(key)
                    if places:
                        out.append((i, places))
                        used[i:i + size] = [True] * size
                        break
        lines = []
        for _, places in sorted(out, key=lambda x: x[0]):
            lines += places[:4]  # one word can be stored in several columns
        return list(dict.fromkeys(lines))[:most]


def note(matches):
    """The lines that are added to the question."""
    if not matches:
        return ""
    return "\nStored values that match words of the question:\n" + "\n".join(
        f"  {quote(t)}.{quote(c)} = '{v.replace(chr(39), chr(39) * 2)}'" for t, c, v in matches)
