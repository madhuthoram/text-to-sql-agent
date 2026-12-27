"""Everything that touches a database: run a query safely, and describe the tables."""

import csv
import multiprocessing
import signal
import sqlite3
import subprocess
import sys
import time
from multiprocessing.connection import Connection
from pathlib import Path

# The only things a query may do. Anything else (INSERT, DROP, ATTACH another
# file, PRAGMA ...) is refused by SQLite itself while it compiles the query.
ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
MOST_BYTES = 50_000_000  # largest result we accept


class QueryError(Exception):
    pass


def connect(path):
    # as_uri() escapes characters such as # and ?, which would otherwise open another file.
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", "replace")
    return conn


def _run(path, sql, seconds, max_rows, hidden):
    def allow(action, a, name, database, view):
        if action not in ALLOWED or (action == sqlite3.SQLITE_FUNCTION and name == "load_extension"):
            return sqlite3.SQLITE_DENY
        # main.table would go around the view that hides the column. (No name: count(*), harmless.)
        if hidden and name and action == sqlite3.SQLITE_READ and database == "main" and not view and a.lower() == hidden[0].lower():
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn = connect(path)
    try:
        if hidden:
            _hide(conn, *hidden)
        conn.execute("PRAGMA hard_heap_limit = 500000000")
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 20_000_000)  # no gigantic strings
        # Normally SQLite reads an unknown "name" as plain text, so a query about a column
        # that does not exist runs and returns nonsense. Make that an error.
        conn.setconfig(sqlite3.SQLITE_DBCONFIG_DQS_DML, False)
        conn.set_authorizer(allow)
        end = time.monotonic() + seconds
        conn.set_progress_handler(lambda: time.monotonic() > end, 10_000)
        found, rows, size = conn.execute(sql), [], 0
        if found.description is None:
            raise QueryError("this is not a query")
        for row in found:
            size += sum(len(v) for v in row if isinstance(v, (str, bytes)))
            if len(rows) == max_rows:
                raise QueryError(f"more than {max_rows} rows")
            if size > MOST_BYTES:
                raise QueryError("the result is too large")
            rows.append(row)
        return rows
    except MemoryError:
        raise QueryError("the query needs too much memory") from None
    except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError) as error:
        message = "query took too long" if "interrupted" in str(error) else str(error)
        raise QueryError(message) from None
    finally:
        conn.close()


def _work(pipe):
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is for the main program
    pipe.send("ready")
    while True:
        try:
            job = pipe.recv()
        except EOFError:
            return
        try:
            pipe.send((_run(*job), None))
        except QueryError as error:
            pipe.send((None, str(error)))


def _start():
    """Start this file as the helper (see the last lines). It ends by itself when we do."""
    pipe, other_end = multiprocessing.Pipe()
    number = other_end.fileno()
    process = subprocess.Popen([sys.executable, __file__, str(number)], pass_fds=[number])
    other_end.close()
    pipe.recv()  # "ready"
    return process, pipe


_helper = None


def run(path, sql, seconds=10.0, max_rows=100_000, hidden=None):
    """Run one read-only query. Raises QueryError if it is refused, wrong, too slow or too big.

    The query runs in a helper process. SQLite can check the clock only between its own small
    steps, and one function call on a huge string is a single step: only killing stops that.

    hidden = (table, column) runs it as if that column did not exist.
    """
    global _helper
    (process, pipe), _helper = _helper or _start(), None  # put back only after a clean answer
    try:
        pipe.send((str(path), sql, seconds, max_rows, hidden))
        if not pipe.poll(seconds + 1):
            raise QueryError("query took too long")
        rows, error = pipe.recv()
    except BaseException as error:
        process.kill()
        process.wait()
        pipe.close()
        if isinstance(error, (EOFError, OSError)):
            raise QueryError("the query crashed SQLite") from None
        raise
    _helper = process, pipe
    if error is not None:
        raise QueryError(error)
    return rows


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def _hide(conn, table, column):
    """Put a view without the column in front of the table. The file is not touched."""
    left = [quote(c) for _, c, *_ in conn.execute(f"PRAGMA main.table_info({quote(table)})") if c != column]
    conn.execute(f"CREATE TEMP VIEW {quote(table)} AS SELECT {', '.join(left)} FROM main.{quote(table)}")


def _descriptions(folder, table):
    """Column notes that come with the benchmark, if there are any."""
    if not folder:
        return {}
    match = [f for f in Path(folder).glob("*.csv") if f.stem.lower() == table.lower()]
    if not match:
        return {}
    text = match[0].read_bytes().decode("utf-8-sig", "replace")
    notes = {}
    for row in csv.DictReader(text.splitlines()):
        name = (row.get("original_column_name") or "").strip().lower()
        parts = [(row.get(k) or "").strip() for k in ("column_name", "column_description", "value_description")]
        seen, note = {name}, []
        for part in parts:
            part = " ".join(part.split())
            if part and part.lower() not in seen:
                seen.add(part.lower())
                note.append(part)
        notes[name] = "; ".join(note)[:160]
    return notes


def _columns(conn, table):
    """[(name, type, position in the primary key or 0)], generated columns included."""
    try:
        return [(name, kind, key) for _, name, kind, _, _, key, secret in conn.execute(f"PRAGMA table_xinfo({quote(table)})")
                if secret != 1]
    except sqlite3.Error:  # a view on a table that is gone
        return []


def describe(path, notes_folder=None, hidden=None, examples=3):
    """The tables, columns, notes, a few example values and links, as short text."""
    conn = connect(path)
    out, links = [], []
    tables = [t for t, in conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
    for table in tables:
        columns = _columns(conn, table)
        if not columns:
            continue
        notes = _descriptions(notes_folder, table)
        out.append(f"TABLE {quote(table)}")
        for column, kind, key in columns:
            if hidden and (table, column) == tuple(hidden):
                continue
            line = f"  {quote(column)} {kind}{' PRIMARY KEY' if key else ''}"
            if notes.get(column.lower()):
                line += f" -- {notes[column.lower()]}"
            # Look only at the first rows: scanning a huge table for examples is slow.
            values = [v for v, in conn.execute(
                f"SELECT DISTINCT {quote(column)} FROM (SELECT {quote(column)} FROM {quote(table)} LIMIT 2000)"
                f" WHERE {quote(column)} IS NOT NULL LIMIT {examples}")]
            values = [v for v in values if len(str(v)) <= 40 and not isinstance(v, bytes)]
            if values and any(k in kind.upper() for k in ("TEXT", "CHAR", "DATE")):
                line += f" e.g. {', '.join(repr(v) for v in values)}"
            out.append(line)
        for _, place, other, here, there, *_ in conn.execute(f"PRAGMA foreign_key_list({quote(table)})"):
            if there is None:  # a link without a column name means the other table's primary key
                there = {key: name for name, _, key in _columns(conn, other)}.get(place + 1)
            if there:
                links.append(f"  {quote(table)}.{quote(here)} = {quote(other)}.{quote(there)}")
    conn.close()
    if links:
        out += ["LINKS", *links]
    return "\n".join(out)


if __name__ == "__main__":
    _work(Connection(int(sys.argv[1])))
