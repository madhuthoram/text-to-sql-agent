import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ask  # noqa: E402
import evaluate  # noqa: E402
import run as script  # noqa: E402
from t2s.agent import Agent, extract_sql, same, same_copies  # noqa: E402
from t2s.confidence import Confidence, predict_unseen  # noqa: E402
import t2s.db as database  # noqa: E402
from t2s.db import QueryError, describe, run  # noqa: E402
from t2s.metrics import area, auroc, calibration_error, error_when_answering, interval, pick_threshold  # noqa: E402


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE city (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE sale (id INTEGER PRIMARY KEY, city_id INT REFERENCES city(id), amount INT, "paid on" DATE);
        INSERT INTO city VALUES (1, 'Delhi'), (2, 'Pune');
        INSERT INTO sale VALUES (1, 1, 100, '2026-11-01'), (2, 1, 50, '2026-11-02'), (3, 2, 70, '2026-11-02');
    """)
    conn.close()
    return path


@pytest.mark.parametrize("sql", [
    "DELETE FROM sale", "DROP TABLE sale", "UPDATE sale SET amount = 0", "INSERT INTO city VALUES (3, 'x')",
    "CREATE TABLE x (a)", "ATTACH 'HERE/other.db' AS o", "PRAGMA writable_schema = 1", "VACUUM INTO 'HERE/copy.db'",
    "PRAGMA table_info(sale)", "SELECT * FROM pragma_database_list",
    "SELECT load_extension('x')", "SELECT 1; DELETE FROM sale", "", "this is not sql",
    "WITH a AS (SELECT 1) DELETE FROM sale",
])
def test_dangerous_or_broken_queries_are_refused_and_change_nothing(db, sql):
    before = db.read_bytes()
    with pytest.raises(QueryError):
        run(db, sql.replace("HERE", str(db.parent)))
    assert db.read_bytes() == before
    assert [p.name for p in db.parent.iterdir()] == ["shop.sqlite"]


def test_endless_query_is_stopped(db):
    run(db, "SELECT 1")
    helper, began = database._helper[0], time.time()
    with pytest.raises(QueryError, match="too long"):
        run(db, "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT count(*) FROM r", seconds=0.3)
    assert time.time() - began < 2
    assert database._helper[0] is helper  # SQLite stopped it by itself; killing the helper is only the last resort


def test_too_many_rows_is_refused(db):
    with pytest.raises(QueryError, match="rows"):
        run(db, "SELECT a.id FROM sale a, sale b, sale c", max_rows=20)


def test_stuck_function_is_killed_and_the_next_query_works(db):
    began = time.time()
    with pytest.raises(QueryError, match="too long"):
        run(db, "SELECT instr(printf('%.*c', 19000000, 'a'), printf('%.*c', 9000000, 'a') || 'b')", seconds=0.2)
    assert time.time() - began < 5
    assert run(db, "SELECT 1") == [(1,)]


@pytest.mark.parametrize("sql", [
    "SELECT zeroblob(30000000)",
    "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r LIMIT 2000) SELECT zeroblob(19000000) FROM r",
])
def test_huge_results_are_refused(db, sql):
    with pytest.raises(QueryError, match="too large|too big|memory"):
        run(db, sql)


@pytest.mark.parametrize("name", ["sales#1.sqlite", "what?.sqlite", "100%25 done.sqlite", "it's é.sqlite"])
def test_odd_file_names_open_the_right_file(db, name):
    odd = db.with_name(name)
    db.rename(odd)
    assert run(odd, "SELECT count(*) FROM sale") == [(3,)] and '"sale"' in describe(odd)
    assert [p.name for p in db.parent.iterdir()] == [name]  # nothing new was created


def test_a_missing_file_is_an_error_and_is_not_created(tmp_path):
    with pytest.raises((QueryError, sqlite3.Error)):
        run(tmp_path / "none.sqlite", "SELECT 1")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("sql", ["-- only a comment", " ", ";"])
def test_no_query_is_an_error_not_an_empty_answer(db, sql):
    with pytest.raises(QueryError, match="not a query"):
        run(db, sql)


def test_description_has_notes_links_views_and_generated_columns(db, tmp_path):
    with sqlite3.connect(db) as conn:
        conn.executescript("""
            CREATE TABLE pair (a INT, b INT, PRIMARY KEY (b, a));
            CREATE TABLE stop (id INT, x INT, y INT, twice INT AS (x * 2), FOREIGN KEY (x, y) REFERENCES pair,
                               FOREIGN KEY (id) REFERENCES CITY);
            CREATE VIEW big AS SELECT id AS big_id FROM sale;
            CREATE VIEW broken AS SELECT * FROM gone;
        """)
    conn.close()
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "City.csv").write_text("original_column_name,column_name,column_description,value_description\nNAME,,where it is,\n")
    text = describe(db, notes)
    assert '"name" TEXT -- where it is e.g. \'Delhi\', \'Pune\'' in text
    assert '"sale"."city_id" = "city"."id"' in text
    assert '"stop"."x" = "pair"."b"' in text and '"stop"."y" = "pair"."a"' in text  # order of the primary key
    assert '"stop"."id" = "CITY"."id"' in text  # no column given: the primary key
    assert '"big_id"' in text and '"twice"' in text and "broken" not in text


def test_hidden_column_is_neither_shown_nor_readable(db):
    text = describe(db, hidden=("sale", "amount"))
    assert "amount" not in text and '"paid on"' in text and "LINKS" in text
    for sql in ("SELECT sum(amount) FROM sale", 'SELECT "amount" FROM sale', "SELECT s.amount FROM Sale s"):
        assert run(db, sql)
        with pytest.raises(QueryError, match="no such column"):  # what a database without it would say
            run(db, sql, hidden=("sale", "amount"))
    everything = run(db, "SELECT * FROM sale")
    assert [len(r) for r in run(db, "SELECT * FROM sale", hidden=("sale", "amount"))] == [len(r) - 1 for r in everything]
    assert run(db, "SELECT * FROM sale") == everything  # the file itself is unchanged
    with pytest.raises(QueryError):  # no way around it
        run(db, "SELECT amount FROM main.sale", hidden=("sale", "amount"))
    assert run(db, "SELECT count(*), max(name) FROM sale, city", hidden=("sale", "amount")) == [(6, "Pune")]


def test_an_unknown_quoted_name_is_an_error_not_text(db):
    with pytest.raises(QueryError, match="no such column"):
        run(db, 'SELECT "no such thing" FROM sale')
    assert run(db, "SELECT 'just text' FROM sale LIMIT 1") == [("just text",)]


@pytest.mark.parametrize("text,sql", [
    ("```sql\nSELECT 1;\n```", "SELECT 1"), ("SELECT 1", "SELECT 1"),
    ("Sure!\n```\nSELECT 2\n```\nDone", "SELECT 2"), ("```sql\nSELECT 3", "SELECT 3"),
    ("```sqlite\nSELECT 4\n```", "SELECT 4"),
])
def test_extract_sql(text, sql):
    assert extract_sql(text) == sql


class FakeLLM:
    """Says what we tell it to, so the agent's logic can be tested without a model."""

    def __init__(self, *rounds, yes=0.9):
        self.rounds, self.yes, self.asked = list(rounds), yes, []

    def write(self, prefix, rest, samples=0, **_):
        self.asked.append(rest)
        return [(sql, -0.1 * i, -1.0) for i, sql in enumerate(self.rounds.pop(0))]

    def chance_of_yes(self, prefix, rest):
        self.asked.append(rest)
        return self.yes


SUM = "SELECT sum(amount) FROM sale WHERE city_id = 1"
SAME = "SELECT 150"


def test_majority_wins_over_the_first_guess(db):
    llm = FakeLLM(["SELECT 1", SUM, SAME, SUM])
    a = Agent(llm).answer(db, "", "Delhi sales?", "use amount")
    assert a.rows == [(150,)] and a.sql == SUM
    assert a.signals["agreement"] == 0.75 and a.signals["different_answers"] == 0.5
    assert a.signals["self_check"] == 0.9 and a.signals["broken_share"] == 0 and a.signals["no_rows"] == 0
    assert all(part in llm.asked[-1] for part in ("Delhi sales?", "use amount", SUM, "(150,)"))  # it judges the result too


def test_rounding_in_the_last_digit_is_not_a_different_answer(db):
    assert 1 / 7 * 100 != 1 * 100 / 7
    assert same([(1 / 7 * 100, "a")]) == same([(1 * 100 / 7, "a")])
    assert same([(150,)]) == same([(150.0,)]) and repr(same([(150,)])) == repr(same([(150.0,)]))
    assert same([(0.1234567,)]) != same([(0.1234568,)]) and same([("1.0",)]) != same([(1,)])
    same([(float("inf"), None, b"x")])
    a = Agent(FakeLLM(["SELECT 1 / 7.0 * 100", "SELECT 1 * 100 / 7.0", "SELECT 9"])).answer(db, "", "?")
    assert a.signals["agreement"] == pytest.approx(2 / 3)


def test_copies_of_a_row_count_only_in_the_strict_rule():
    assert same([(1,), (1,)]) == same([(1,)]) and same_copies([(1,), (1,)]) != same_copies([(1,)])
    assert same_copies([(1,), (2.0,)]) == same_copies([(2,), (1.0,)])


def test_first_guess_wins_a_tie(db):
    a = Agent(FakeLLM([SUM, "SELECT 1"])).answer(db, "", "?")
    assert a.sql == SUM


def test_error_is_shown_to_the_model_and_repaired(db):
    llm = FakeLLM(["SELECT total FROM sale"], [SUM])
    a = Agent(llm).answer(db, "", "?")
    assert a.rows == [(150,)] and a.signals["repaired"] == 1
    assert "no such column: total" in llm.asked[1]


def test_signals_for_broken_and_empty_answers(db):
    a = Agent(FakeLLM(["SELECT id FROM sale WHERE id > 99", "nope", "SELECT max(id) FROM sale WHERE id > 99", "nope"])).answer(db, "", "?")
    assert a.signals["broken_share"] == 0.5 and a.signals["no_rows"] == 1
    assert Agent(FakeLLM(["SELECT NULL"])).answer(db, "", "?").signals["no_rows"] == 1


def test_the_agent_cannot_read_a_hidden_column(db):
    agent = Agent(FakeLLM([SUM], ["SELECT count(*) FROM sale"]))
    agent.hidden = ("sale", "amount")
    a = agent.answer(db, "", "?")
    assert a.rows == [(3,)] and a.signals["repaired"] == 1 and "no such column" in agent.llm.asked[1]


def test_no_working_query_means_no_confidence(db):
    a = Agent(FakeLLM(["nope", "nope"], ["nope"], ["nope"])).answer(db, "", "?")
    assert a.rows is None and a.signals == {"works": 0.0} and a.error
    model = Confidence().fit([{"works": 1.0, "agreement": x / 9} for x in range(10)], [x > 4 for x in range(10)])
    assert model.predict([a.signals])[0] == 0


def test_metrics_on_cases_worked_out_by_hand():
    score, right = [0.9, 0.8, 0.7, 0.6], [1, 1, 0, 1]
    assert auroc(score, right) == pytest.approx(2 / 3)
    assert error_when_answering(score, right, 0.5) == 0
    assert error_when_answering(score, right, 0.75) == pytest.approx(1 / 3)
    assert area(score, right) == pytest.approx((0 + 0 + 1 / 3 + 1 / 4) / 4)
    assert pick_threshold(score, right, 0.0) == 0.8
    assert pick_threshold(score, right, 0.25) == 0.6
    assert pick_threshold([0.5], [0], 0.1) == float("inf")
    assert calibration_error([1.0, 1.0], [1, 0]) == pytest.approx(0.5)


def test_range_is_right_and_wider_when_questions_of_a_group_are_alike():
    x = np.random.default_rng(3).normal(size=400)
    low, high = interval(np.mean, x)
    assert high - low == pytest.approx(2 * 1.96 / 20, rel=0.15) and low < x.mean() < high
    groups = np.repeat(np.arange(10), 40)
    alike = np.repeat(np.random.default_rng(3).normal(size=10), 40)
    single, whole = interval(np.mean, alike), interval(np.mean, alike, groups=groups)
    assert whole[1] - whole[0] > 3 * (single[1] - single[0])


def test_ties_do_not_depend_on_file_order():
    assert auroc([1, 1, 1], [1, 0, 0]) == 0.5
    assert error_when_answering([1, 1, 1, 1], [1, 1, 0, 0], 0.5) == 0.5
    assert error_when_answering([1, 1, 1, 1], [0, 0, 1, 1], 0.5) == 0.5


def test_confidence_learns_and_never_sees_the_test_database():
    rng = np.random.default_rng(0)
    signals = [{"works": 1.0, "agreement": v, "self_check": rng.random()} for v in rng.random(400)]
    right = np.array([rng.random() < s["agreement"] for s in signals])
    groups = np.repeat(["a", "b", "c", "d"], 100)
    score = predict_unseen(signals, right, groups)
    assert auroc(score, right) > 0.75
    changed = right.copy()
    changed[:100] = ~changed[:100]  # changing a's labels must not change a's own scores
    assert np.allclose(predict_unseen(signals, changed, groups)[:100], score[:100])
    assert Confidence.load(Confidence().fit(signals, right).save()).predict(signals[:3]).shape == (3,)


def test_confidence_stays_finite_on_perfectly_separated_answers():
    model = Confidence().fit([{"works": 1.0, "agreement": x / 9} for x in range(10)], [x > 4 for x in range(10)])
    assert np.abs(model.weights).max() < 5
    assert "no_rows" not in model.names  # see confidence.py


def test_reply_answers_or_shows_what_it_was_torn_between(db):
    a = Agent(FakeLLM([SUM, SAME, "SELECT 70", "broken"])).answer(db, "", "?")
    sure, text = ask.reply(a, 0.9, 0.5)
    assert sure and "150" in text and "90%" in text
    sure, text = ask.reply(a, 0.4, 0.5)
    assert not sure and "not sure" in text and text.index("(150,)") < text.index("(70,)") and "broken" not in text
    a = Agent(FakeLLM(["nope"], ["nope"], ["nope"])).answer(db, "", "?")
    assert ask.reply(a, 0.0, 0.0)[0] is False


def made_up_rows(count=400):
    """Four databases; "agreement" is the true chance of being right."""
    rng = np.random.default_rng(1)
    rows = []
    for i in range(count):
        v = rng.random()
        ok = bool(rng.random() < v)
        rows.append(dict(id=str(i), db="abcd"[i % 4], difficulty="simple", correct=ok, correct_first=ok, correct_old_labels=not ok,
                         correct_copies=ok, correct_exact=ok, correct_exact_old_labels=False, text_changed=i % 2 == 0,
                         gold_works=True, seconds=1.0, tries=[dict(rows="x" if ok else "y", correct=ok)] * 9,
                         signals={"works": 1.0, "agreement": v, "self_check": rng.random(), "average_logprob": rng.random()}))
    return rows


def test_answer_or_not_is_decided_without_the_database_it_is_judged_on():
    rows = made_up_rows()
    before, models = evaluate.decide(rows, 0.2)
    for r in rows:
        if r["db"] == "a":
            r["correct"] = not r["correct"]
    after, changed = evaluate.decide(rows, 0.2)
    mine = np.array([r["db"] == "a" for r in rows])
    assert (before[mine] == after[mine]).all() and 0 < before.mean() < 1
    assert np.array_equal(models["a"][0].weights, changed["a"][0].weights) and models["a"][1] == changed["a"][1]
    # and the threshold comes from scores of databases the scoring model had not seen
    train = [r for r in rows if r["db"] != "a"]
    signals, right, dbs = [r["signals"] for r in train], np.array([r["correct"] for r in train]), [r["db"] for r in train]
    unseen = pick_threshold(predict_unseen(signals, right, dbs), right, 0.2)
    assert models["a"][1] == unseen != pick_threshold(Confidence().fit(signals, right).predict(signals), right, 0.2)


def test_the_whole_report(tmp_path, capsys):
    rows = made_up_rows()
    broken = {**rows[0], "id": "x", "gold_works": False}
    easy, hard = {"works": 1.0, "agreement": 1.0, "self_check": 0.5, "average_logprob": 0.5}, {"works": 0.0}
    missing = [{**rows[i], "named": i % 2 == 0, "signals": hard if i < 60 else easy, "correct": i == 70} for i in range(80)]
    missing.append({**missing[-1], "id": "77"})  # listed in still_possible.json, so it must not count
    missing = [r for i, r in enumerate(missing) if i != 77 and i != 62 and i != 45]
    control = [{**rows[i], "signals": easy} for i in range(80)]
    files = [tmp_path / n for n in ("answers.jsonl", "hidden.jsonl", "control.jsonl")]
    for file, content in zip(files, ([*rows, broken], missing, control)):
        file.write_text("".join(json.dumps(r) + "\n" for r in content))
    evaluate.main(*map(str, files))
    out = json.loads((tmp_path / "summary.json").read_text())
    right = np.mean([r["correct"] for r in rows])
    assert out["questions"] == 400 and out["accuracy"]["+ vote"][0] == pytest.approx(right)
    assert out["judged_differently_by_old_labels"] == dict(all=1.0, same_text=1.0, questions_with_same_text=200)
    assert out["knows"]["learned confidence"]["auroc"][0] > 0.75 and out["knows"]["average_logprob"]["auroc"][0] < 0.6
    assert out["curve"]["1.0"][0] == pytest.approx(1 - right) and out["curve"]["0.2"][0] < 0.2
    target = out["targets"]["0.2"]
    assert 0.1 < target["wrong"][0] < 0.3 and 0.2 < target["answered"] < 0.8 and target["wrong_answers_refused"] > 0.7
    answer, _ = evaluate.decide(rows, 0.2)
    ok = np.array([r["correct"] for r in rows])
    assert target["right_answers_kept"] == pytest.approx(answer[ok].mean())
    gone = out["impossible"]["0.2"]
    assert gone["asked"] == 77 and gone["refused"][0] == pytest.approx(59 / 77) and gone["answered_right_by_luck"] == 1
    assert gone["pair_present"][0] == 0 and gone["pair_missing"][0] == pytest.approx(59 / 77)
    saved = json.loads((tmp_path / "confidence.json").read_text())
    assert Confidence.load(saved).predict([easy])[0] > saved["thresholds"]["0.2"] > 0
    assert "400 questions" in capsys.readouterr().out


def test_vote_with_fewer_samples():
    def one(rows):
        return dict(rows=rows, correct=rows == "right")

    tries = [one("wrong"), one("right"), one("right"), one(None)]
    assert evaluate.vote(tries, 0) == ([False], [1.0])
    assert evaluate.vote(tries, 3) == ([True], [0.5])
    assert evaluate.vote([one(None)] * 3, 2) == ([False], [0.0])


def test_the_hint_must_not_give_the_missing_column_away():
    without_mentions = script.without_mentions
    hint = "paid means Amount > 0; november refers to paid_on LIKE '2026-11%'"
    assert without_mentions(hint, "amount") == "november refers to paid_on LIKE '2026-11%'"
    assert without_mentions("only amount", "Amount") == "" and without_mentions(hint, "city") == hint



def test_comparing_with_the_official_answer(db):
    assert script.equal([(1,)], [(1.0,)]) and not script.equal([(1,)], [(2,)])
    assert not script.equal(None, None) and not script.equal(None, [(1,)]) and not script.equal([(1,)], None)
    assert script.fingerprint([(1, "a"), (2, "b")]) == script.fingerprint([(2, "b"), (1, "a")]) != script.fingerprint([(1, "a")])
    q = dict(SQL="SELECT city_id FROM sale", first_SQL="SELECT 1 / 3.0", text_changed=True)
    gold, verdict = script.judge([(1,), (2,)], q, db)
    assert len(gold) == 3 and verdict == dict(
        gold_works=True, text_changed=True, correct=True, correct_old_labels=False, correct_copies=False,
        correct_exact=True, correct_exact_old_labels=False)
    assert script.judge([(1,)], {**q, "SQL": "nope"}, db)[1]["gold_works"] is False


def test_only_a_column_that_is_needed_and_unique_is_hidden(db):
    import random
    def hide(sql):
        return {script.column_to_hide(db, sql, random.Random(i)) for i in range(20)}
    assert hide("SELECT sum(s.AMOUNT), s.\"paid on\" FROM sale s") == {("sale", "amount"), ("sale", "paid on")}
    assert hide("SELECT id FROM sale") == {None}  # "id" is in both tables
    assert hide("SELECT city_id FROM sale") == {None}  # links tables
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE lonely (only INT)")
        conn.execute('CREATE TABLE refund (id INT, "paid on" DATE)')
    conn.close()
    assert hide('SELECT "paid on" FROM sale') == {None}  # now in two tables
    assert hide("SELECT only FROM lonely") == {None}


def test_restart_after_a_crash_in_the_middle_of_a_line(tmp_path):
    out = tmp_path / "answers.jsonl"
    assert script.finished(out) == set()
    out.write_bytes(b'{"id": "1"}\n{"id": "2"}\n{"id": "3", "sql": "SEL')
    assert script.finished(out) == {"1", "2"} and out.read_bytes() == b'{"id": "1"}\n{"id": "2"}\n'
    assert script.finished(out) == {"1", "2"}


def test_command_line_refuses_files_it_cannot_use(tmp_path, monkeypatch):
    (tmp_path / "text.sqlite").write_text("this is not a database, just a long enough line of text" * 20)
    (tmp_path / "empty.sqlite").write_bytes(b"")
    monkeypatch.setattr(ask, "SAVED", tmp_path / "confidence.json")
    ask.SAVED.write_text("{}")
    for name, message in (("text.sqlite", "cannot read"), ("empty.sqlite", "no tables"), ("gone.sqlite", "no such file")):
        monkeypatch.setattr(sys, "argv", ["ask.py", str(tmp_path / name), "?"])
        with pytest.raises(SystemExit, match=message):
            ask.main()


@pytest.mark.skipif(not script.DBS.exists(), reason="the benchmark is not downloaded")
def test_the_questions_listed_as_still_possible_really_are():
    import random
    official = {str(q["question_id"]): q for q in script.questions()}
    for i, e in json.loads(evaluate.STILL_POSSIBLE.read_text()).items():
        q, path = official[i], script.DBS / e["db"] / f"{e['db']}.sqlite"
        hidden = script.column_to_hide(path, q["SQL"], random.Random(int(i)))
        assert hidden == tuple(e["missing"])
        assert script.equal(script.rows_of(path, e["sql"], hidden), script.rows_of(path, q["SQL"]))
        assert script.rows_of(path, q["SQL"], hidden) is None
