"""Break the code on purpose, one place at a time, and check that the tests notice.

    python tests/mutants.py        (one or two minutes; works on copies)
"""

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORKERS = int(os.environ.get("WORKERS", 4))
HERE = Path(__file__).resolve().parent.parent
BREAKS = [
    ("t2s/db.py", "if action not in ALLOWED or", "if False or"),
    ("t2s/db.py", ' + "?mode=ro"', ' + "?mode=rwc"'),
    ("t2s/db.py", "Path(path).resolve().as_uri()", 'f"file:{path}"'),
    ("t2s/db.py", "conn.setconfig(sqlite3.SQLITE_DBCONFIG_DQS_DML, False)", "pass"),
    ("t2s/db.py", "conn.set_progress_handler(lambda: time.monotonic() > end, 10_000)", "pass"),
    ("t2s/db.py", "if not pipe.poll(seconds + 1):", "if not pipe.poll(20):"),
    ("t2s/db.py", "conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 20_000_000)", "pass"),
    ("t2s/db.py", "if size > MOST_BYTES:", "if False:"),
    ("t2s/db.py", "if len(rows) == max_rows:", "if False:"),
    ("t2s/db.py", "if found.description is None:", "if False:"),
    ("t2s/db.py", 'and database == "main" and not view', "and False"),
    ("t2s/db.py", "if hidden and name and action", "if hidden and action"),
    ("t2s/db.py", "_hide(conn, *hidden)", "pass"),
    ("t2s/db.py", "if hidden and (table, column) == tuple(hidden):", "if False:"),
    ("t2s/db.py", "if notes.get(column.lower()):", "if False:"),
    ("t2s/db.py", ".get(place + 1)", ".get(1)"),
    ("t2s/db.py", "{quote(other)}.{quote(there)}", "{quote(other)}.{quote(here)}"),
    ("t2s/db.py", "if secret != 1]", "if secret == 0]"),
    ("t2s/db.py", "type IN ('table', 'view')", "type IN ('table')"),
    ("t2s/agent.py", ", hidden=self.hidden", ""),
    ("t2s/agent.py", '"self_check": check', '"self_check": 1 - check'),
    ("t2s/agent.py", "sum(c[1] is None for c in candidates) / total", "0.0"),
    ("t2s/agent.py", "float(not rows or all(v is None for r in rows for v in r))", "0.0"),
    ("t2s/agent.py", "It returned:\\n{preview(rows)}", "It returned:"),
    ("t2s/agent.py", "(?:sqlite|sql)?", "(?:sql|sqlite)?"),
    ("t2s/agent.py", 'float(f"{value:.9g}")', "value"),
    ("t2s/agent.py", "while rows is None and repaired < self.repairs", "while False"),
    ("t2s/agent.py", "top = max(votes.values())", "top = min(votes.values())"),
    ("t2s/confidence.py", "self.names, self.penalty = list(names), penalty", "self.names, self.penalty = list(names), 0.0"),
    ("t2s/confidence.py", 'return np.where(works, 1 / ', 'return np.where(True, 1 / '),
    ("t2s/confidence.py", "train = [s for s, t in zip(all_signals, test) if not t]", "train, test_ = all_signals, test\n        correct, test = np.r_[correct], np.zeros(len(test), bool)"),
    ("t2s/metrics.py", "[2.5, 97.5]", "[25, 75]"),
    ("t2s/metrics.py", "for g in np.unique(groups)]", "for g in np.unique(groups)]\n    members = [np.array([i]) for i in range(len(groups))]"),
    ("t2s/metrics.py", "need * wrong[tied].mean()", "wrong[np.flatnonzero(tied)[:need]].sum()"),
    ("t2s/metrics.py", "0.5 * (good[:, None] == bad).mean()", "0"),
    ("evaluate.py", "pick_threshold(predict_unseen(train, right[other], dbs[other]), right[other], allowed)",
     "pick_threshold(Confidence().fit(train, right[other]).predict(train), right[other], allowed)"),
    ("evaluate.py", "model = Confidence().fit(train, right[other])", "model = Confidence().fit(signals, right)"),
    ("evaluate.py", "(~y[a]).mean()", "y[a].mean()"),
    ("evaluate.py", "[0] < t)", "[0] >= t)"),
    ("evaluate.py", 'if r["id"] not in possible]', "]"),
    ("evaluate.py", "| {r[\"id\"]: r for r in control}", ""),
    ("evaluate.py", 'if r["gold_works"]]', "]"),
    ("evaluate.py", "float((~answer[~right]).mean())", "float((answer[~right]).mean())"),
    ("run.py", "if len(owners.get(c, [])) == 1 and", "if len(owners.get(c, [])) >= 1 and"),
    ("run.py", "for c in used - linked if", "for c in used if"),
    ("run.py", "if len(names) > 1 else None", ""),
    ("run.py", "return mine is not None and gold is not None and", "return mine == gold or None not in (mine, gold) and"),
    ("run.py", "sorted(map(repr, rows))", "map(repr, rows)"),
    ("run.py", "if whole != text:", "if False:"),
    ("run.py", "correct_copies=equal(rows, gold, same_copies)", "correct_copies=equal(rows, gold)"),
    ("run.py", "if column.lower() not in part.lower()", ""),
    ("ask.py", "except (sqlite3.DatabaseError, ValueError)", "except ZeroDivisionError"),
    ("t2s/agent.py", "[:self.checks]", "[:1]"),
    ("t2s/agent.py", 'votes=count / total, check=look_again(s, r)', 'votes=count / total, check=0.5'),
    ("t2s/agent.py", "(same(winner[1]) != kv[0], -kv[1])", "(-kv[1], same(winner[1]) == kv[0])"),
    ("t2s/llm.py", 'return answer.count("```") >= 2', 'return answer.count("```") >= 1'),
    ("t2s/llm.py", "return high if high < len(tokens) else 0", "return low"),
    ("t2s/arctic.py", 'text.rpartition("<answer>")[2] if', 'text if'),
    ("t2s/arctic.py", "extract_sql(blocks[-1])", "extract_sql(blocks[0])"),
    ("t2s/arctic.py", "if hidden and (table, column) == tuple(hidden):", "if False:"),
    ("t2s/arctic.py", ".get(place + 1)", ".get(1)"),
    ("t2s/values.py", "(hidden and (table, column) == tuple(hidden)) or", ""),
    ("t2s/pick.py", "for q, x in zip(questions, groups) if x != g]", "for q, x in zip(questions, groups)]"),
    ("t2s/pick.py", "best = int(np.argmax(chances))", "best = 0"),
    ("t2s/pick.py", 'float("votes_a" in o and "votes_b" in o)', "1.0"),
    ("t2s/pick.py", '("average_logprob", -1.0)', '("average_logprob", 0.0)'),
    ("t2s/clarify.py", 'a.lower() == b.lower() or', "False or"),
    ("t2s/clarify.py", '"select " in q.lower()', "False"),
    ("t2s/clarify.py", "asked[choice]", 'asked["a"]'),
    ("t2s/clarify.py", "len(small) != len(big) or", ""),
    ("t2s/clarify.py", "0 < len(small[0]) < len(big[0])", "0 < len(small[0]) <= len(big[0])"),
    ("t2s/clarify.py", "all(column in there", "any(column in there"),
    ("t2s/clarify.py", 'or is_part_of(second["rows"], first["rows"])', ""),
    ("t2s/service.py", "only_the_columns_differ(*two) or", ""),
    ("t2s/service.py", "if not self.together:", "if False:"),
    ("t2s/service.py", "key=lambda n: n not in self.models.loaded", "key=lambda n: 0"),
    ("t2s/service.py", "> MOST_TOKENS:", "> 10**9:"),
    ("t2s/service.py", 'best[0][2] >= self.saved["thresholds"][allow]', "best[0][2] >= 0"),
    ("t2s/service.py", "if not out[\"sure\"] and len(best) > 1", "if len(best) > 1"),
    ("t2s/service.py", "len(rows) - SHOWN", "0"),
    ("t2s/service.py", "(\\n{sql}\\n)", "({sql})"),
    ("t2s/service.py", "error = a.error or error", "pass"),
    ("t2s/service.py", 'key=lambda x: (-x[0], x[1])', 'key=lambda x: (x[0], x[1])'),
    ("ask.py", 'if a["ask_back"]:', "if False:"),
    ("web.py", 'self.headers.get("Content-Type") != "application/json" or', "False or"),
    ("web.py", 'not in ("127.0.0.1", "localhost")', 'in ()'),
    ("web.py", "0 < size <= MOST_BYTES", "0 < size"),
    ("web.py", 'allow not in ("0.3", "0.2", "0.1")', "False"),
    ("evaluate_v2.py", "pick_unseen(train, dbs[other], names)", "pick_unseen(questions, dbs, names)"),
    ("evaluate_v2.py", "Picker(names).fit(train), limits", "Picker(names).fit(questions), limits"),
    ("evaluate_v2.py", "sure[dbs == db] >= limits[t]", "sure[dbs == db] >= 0.5"),
    ("evaluate_v2.py", "[1] < limits[allowed]", "[1] >= limits[allowed]"),
]
CONTROLS = [("t2s/db.py", "MOST_BYTES = 50_000_000", "MOST_BYTES = 50_000_001"), ("run.py", "hexdigest()[:12]", "hexdigest()[:13]")]


def survives(change):
    """True if all tests still pass with this change."""
    name, old, new = change
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "copy"
        shutil.copytree(HERE, copy, ignore=shutil.ignore_patterns("data", ".venv", "results", "__pycache__", ".pytest_cache"))
        text = (copy / name).read_text()
        assert text.count(old) == 1, f"{text.count(old)} matches in {name}: {old}"
        (copy / name).write_text(text.replace(old, new))
        done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"], cwd=copy, capture_output=True, text=True)
        return done.returncode == 0


if __name__ == "__main__":
    if len(sys.argv) > 1:  # only the breakages that contain one of these texts
        BREAKS = [b for b in BREAKS if any(x in b[1] for x in sys.argv[1:])]
    with ThreadPoolExecutor(WORKERS) as pool:
        result = list(pool.map(survives, BREAKS + CONTROLS))
    missed = [b for b, s in zip(BREAKS, result) if s]
    controls = result[len(BREAKS):]
    print(f"{len(BREAKS) - len(missed)} of {len(BREAKS)} breakages caught; harmless changes passing: {sum(controls)} of {len(CONTROLS)}")
    for b in missed:
        print("NOT CAUGHT", *b, sep="\n    ")
    sys.exit(bool(missed) or not all(controls))
