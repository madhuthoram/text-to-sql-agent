"""Tests for the second version: stored values, the thinking model's format, picking, asking back and the web page."""

import json
import sqlite3
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ask  # noqa: E402
import evaluate_v2 as score  # noqa: E402
import run as script  # noqa: E402
import web  # noqa: E402
from t2s.agent import Agent  # noqa: E402
from t2s.arctic import Thinking, tables  # noqa: E402
from t2s.clarify import ask_back, only_the_columns_differ, read, with_choice  # noqa: E402
from t2s.llm import LLM  # noqa: E402
from t2s.pick import ONE, TWO, Picker, options, options_of_two, pick_unseen  # noqa: E402
from t2s.service import Models, Service  # noqa: E402
from t2s.values import Values, note, plain  # noqa: E402


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE city (id INTEGER PRIMARY KEY, name TEXT, secret TEXT);
        CREATE TABLE sale (id INTEGER, line INTEGER, city_id INT REFERENCES city(id), state TEXT, amount INT, PRIMARY KEY (id, line));
        INSERT INTO city VALUES (1, 'New Delhi', 'Zebra'), (2, 'Pune', 'Tiger'), (3, 'Côte d''Or', NULL);
        INSERT INTO sale VALUES (1, 1, 1, 'PAID', 100), (2, 1, 2, 'cancelled', 50), (3, 1, 2, 'PAID', 70);
    """)
    conn.close()
    return path


# --- stored values ---

def test_stored_spelling_is_found(db):
    v = Values(db)
    assert v.matches("paid sales in new delhi's shops") == [("sale", "state", "PAID"), ("city", "name", "New Delhi")]
    assert v.matches("Sales in Côte d'Or?") == [("city", "name", "Côte d'Or")]
    assert v.matches("how many of the sales are there") == [] and v.matches("") == []
    assert plain("  St. John's-Wood ") == "st john's-wood"


def test_longest_piece_wins(tmp_path):
    path = tmp_path / "x.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("CREATE TABLE t (a TEXT); INSERT INTO t VALUES ('York'), ('New York City'), ('City');")
    conn.close()
    assert Values(path).matches("people in New York City") == [("t", "a", "New York City")]


def test_values_of_a_hidden_column_stay_hidden(db):
    assert Values(db).matches("zebra") == [("city", "secret", "Zebra")]
    assert Values(db, hidden=("city", "secret")).matches("zebra") == []


def test_note_is_valid_sql_text(db):
    text = note([("city", "name", "Côte d'Or")])
    assert text.endswith("\"city\".\"name\" = 'Côte d''Or'") and note([]) == ""


# --- the model that thinks first ---

def test_only_the_final_query_counts():
    assert Thinking.read("<think> ```sql\nSELECT 1\n``` </think>\n<answer> so\n```sql\nSELECT 2;\n```\n</answer>") == "SELECT 2"
    assert Thinking.read("a </think><answer>```sql\nSELECT 2\n``` better ```sql\nSELECT 3\n```</answer>") == "SELECT 3"
    assert Thinking.read("a </think><answer>```sql\nSELECT 4") == "SELECT 4"
    assert Thinking.read("<think>```sql\nSELECT 1\n```</think><answer>SELECT 5") == "SELECT 5"  # the draft is not the answer


def test_tables_as_create_table(db):
    text = tables(db)
    assert 'FOREIGN KEY ("city_id") REFERENCES "city" ("id")' in text and 'PRIMARY KEY ("id", "line")' in text and "'PAID'" in text
    sqlite3.connect(":memory:").executescript(text)  # it is real SQL
    assert "secret" not in tables(db, hidden=("city", "secret"))


def test_links_of_two_columns(tmp_path):
    path = tmp_path / "x.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("CREATE TABLE p (x INT, y INT, PRIMARY KEY (x, y)); CREATE TABLE c (a INT, b INT, FOREIGN KEY (a, b) REFERENCES p)")
    conn.close()
    text = tables(path)
    assert '("a") REFERENCES "p" ("x")' in text and '("b") REFERENCES "p" ("y")' in text


class Letters:
    """A pretend tokenizer: one token is one letter."""
    def decode(self, tokens):
        return "".join(tokens)


def test_thoughts_do_not_count_and_it_stops_after_the_query():
    llm = object.__new__(LLM)
    llm.tokenizer = Letters()
    text = "think ```sql a``` <answer>```sql\nSELECT 1\n```"
    assert text[llm._after(list(text), "<answer>"):] == "```sql\nSELECT 1\n```" and llm._after(list("no marker"), "<answer>") == 0
    assert llm._after(list(text), None) == 0
    done = [i for i in range(1, len(text) + 1) if llm._complete(list(text[:i]), "<answer>")]
    assert done == [len(text)]


# --- picking ---

def group(rows, votes, check, correct, **more):
    return dict(rows=rows, sql=f"SELECT {rows}", votes=votes, check=check, first=0.0, average_logprob=-0.1, lowest_logprob=-1.0, sql_length=1.0,
                no_rows=0.0, correct=correct) | more


def question(*groups):
    return dict(groups=list(groups), signals=dict(works=1.0, different_answers=len(groups) / 9, broken_share=0.0))


def test_picker_learns_to_trust_the_check():
    rng, questions, dbs = np.random.default_rng(0), [], []
    for i in range(120):  # the most popular answer is wrong half of the time, and the check knows
        first = bool(rng.random() < 0.5)
        questions.append(options(question(group("a", 0.6, 0.8 if first else 0.2, first), group("b", 0.4, 0.2 if first else 0.8, not first))))
        dbs.append(f"db{i % 4}")
    right, sure = pick_unseen(questions, dbs, ONE)
    assert right.mean() == 1 and sure.min() > 0.8
    assert Picker().fit(questions).pick([]) == (None, 0.0)


def test_a_database_is_never_judged_by_its_own_answers():
    # In database x the check lies. A picker that had seen x would know.
    normal = [options(question(group("a", 0.5, 0.9, True), group("b", 0.5, 0.1, False))) for _ in range(40)]
    lying = [options(question(group("a", 0.5, 0.9, False), group("b", 0.5, 0.1, True))) for _ in range(200)]
    right, _ = pick_unseen(normal + lying, ["n"] * 20 + ["m"] * 20 + ["x"] * 200, ONE)
    assert not right[40:].any()


def test_two_models_support_the_same_answer():
    found = options_of_two(question(group("a", 0.7, 0.9, True), group("b", 0.3, 0.5, False)), question(group("a", 1.0, 0.8, True)))
    a, b = found
    assert a["both"] == 1 and (a["votes_a"], a["votes_b"], a["check_b"]) == (0.7, 1.0, 0.8)
    assert b["both"] == 0 and b["votes_b"] == 0 and b["average_logprob_b"] == -1 and all(k in o for o in found for k in TWO)


# --- the agent looks again at each different answer ---

class Pretend:
    def __init__(self, texts, checks=None):
        self.texts, self.checks, self.seen = texts, checks or {}, []

    def write(self, head, rest, samples=0, **_):
        self.seen.append(head + rest)
        return [(t, -0.1, -1.0) for t in self.texts[:samples + 1]]

    def count(self, text):
        return len(text)

    def chance_of_yes(self, head, rest):
        return next((v for k, v in self.checks.items() if k in rest), 0.5)


def test_every_different_answer_is_checked(db):
    llm = Pretend(["```sql\nSELECT 1\n```", "```sql\nSELECT 2\n```", "```sql\nSELECT 2 AS x\n```", "```sql\nSELECT nope\n```"], {"SELECT 1": 0.9, "SELECT 2": 0.3})
    a = Agent(llm, samples=3, checks=4).answer(db, "", "?", values="\nSTORED")
    assert [(g["votes"], g["check"], g["first"]) for g in a.groups] == [(0.5, 0.3, 0.0), (0.25, 0.9, 1.0)]
    assert a.sql == "SELECT 2" and a.signals["self_check"] == 0.3 and "STORED" in llm.seen[0]
    assert len(Agent(llm, samples=3).answer(db, "", "?").groups) == 1


def test_on_a_tie_the_best_guess_comes_first(db):
    a = Agent(Pretend(["```sql\nSELECT 1\n```", "```sql\nSELECT 2\n```"], {"SELECT 1": 0.9, "SELECT 2": 0.3}), samples=1, checks=4).answer(db, "", "?")
    assert a.sql == a.groups[0]["sql"] == "SELECT 1" and a.signals["self_check"] == 0.9


def test_practice_and_test_never_share_a_question():
    if not script.DBS.exists():
        pytest.skip("the benchmark is not here")
    mine, test = script.practice(), script.questions()
    assert len(mine) == 215 and not {q["question_id"] for q in mine} & {q["question_id"] for q in test}
    assert not {q["question"].lower() for q in mine} & {q["question"].lower() for q in test}
    assert [q["question_id"] for q in mine] == [q["question_id"] for q in script.practice()]


# --- asking back ---

def test_asking_back():
    good = "QUESTION: Should cancelled orders count?\nA: Only paid orders\nB: **All orders**"
    asked = read(good)
    assert asked == dict(question="Should cancelled orders count?", a="Only paid orders", b="All orders")
    assert with_choice("a sale is paid;", asked, "b") == "a sale is paid; Should cancelled orders count? Answer: All orders"
    assert with_choice("", asked, "a").startswith("Should")
    assert read("I do not know") is None and read("QUESTION: x\nA: same\nB: Same") is None
    assert read("QUESTION: Do you want SELECT 1?\nA: x\nB: y") is None
    llm = Pretend([good])
    g = dict(sql="SELECT 1", rows=[(1,)])
    assert ask_back(llm, "How many?", "h", g, g | dict(sql="SELECT 2")) == asked and "SELECT 2" in llm.seen[0]


def test_an_extra_column_is_no_real_difference():
    city, both = dict(rows=[("Pune",), ("Delhi",)], columns=["city"]), dict(rows=[(5, "Pune"), (3, "Delhi")], columns=["sales", "city"])
    asked = only_the_columns_differ(city, both)
    assert asked["a"] == "city" and asked["b"] == "sales, city"
    assert only_the_columns_differ(both, city)["a"] == "sales, city"
    for other in (dict(rows=[("Pune",), ("Agra",)], columns=["city"]), dict(rows=[("Pune",)], columns=["city"]), dict(rows=[], columns=["city"]), both, city | dict(columns=[])):
        assert only_the_columns_differ(other, both) is None
    three = dict(rows=[("Pune", 5, 6)], columns=["city", "sales", "orders"])  # one column is the same, the other is not
    assert only_the_columns_differ(dict(rows=[("Pune", 7)], columns=["city", "sales"]), three) is None
    assert only_the_columns_differ(dict(rows=[()], columns=["x"]), dict(rows=[(1,)], columns=["x"])) is None


# --- both models behind one question ---

WEIGHTS = dict(names=["votes_a", "votes_b"], weights=[0.0, 1.0, 1.0], mean=[0.5, 0.5], std=[0.5, 0.5], thresholds={"0.3": 0.5, "0.2": 0.7, "0.1": 0.95})
ALONE = dict(names=["votes"], weights=[0.0, 1.0], mean=[0.0], std=[1.0], thresholds={"0.3": 0.5, "0.2": 0.7, "0.1": 0.9})
SAVED = dict(both=dict(samples=dict(coder=2, arctic=1), **WEIGHTS), coder=dict(samples=dict(coder=2), **ALONE))


class PretendModels(Models):
    def __init__(self, coder, arctic, together=False):
        super().__init__(together)
        self.made, self.log = dict(coder=coder, arctic=arctic), []

    def load(self, name):
        self.log.append(name)
        return self.made[name]

    def forget(self):
        self.loaded.clear()


def code(*queries):
    return [f"```sql\n{q}\n```" for q in queries]


def thought(*queries):
    return [f"hm </think><answer>```sql\n{q}\n```" for q in queries]


DELHI, PUNE = "SELECT name FROM city WHERE id = 1", "SELECT name FROM city WHERE id = 2"


def test_agreeing_models_give_an_answer(db):
    models = PretendModels(Pretend(code(DELHI, PUNE, DELHI)), Pretend(thought(DELHI, DELHI)))
    a = Service(db, models=models, saved=SAVED).ask("Which city is first?", "h")
    assert a["sure"] and a["ask_back"] is None and a["readings"][0]["rows"] == [["New Delhi"]] and a["readings"][0]["columns"] == ["name"]
    assert [r["rows"] for r in a["readings"]] == [[["New Delhi"]], [["Pune"]]] and a["readings"][0]["chance"] > 0.7 > a["readings"][1]["chance"]
    assert "How sure" in ask.as_text(a) and "New Delhi" in ask.as_text(a) and "Pune" not in ask.as_text(a)
    seen = models.made["coder"].seen, models.made["arctic"].seen  # each one gets the prompt it knows
    assert "careful data analyst" in seen[0][0] and "CREATE TABLE" in seen[1][0] and all("Which city is first?" in s[0] for s in seen)
    assert not any("Two analysts" in x for x in seen[0])  # it does not bother the person when it is sure


def test_models_that_disagree_ask_back(db):
    asked = "QUESTION: Which one?\nA: The first\nB: The second"
    coder = Pretend(code(PUNE, PUNE, PUNE))
    coder.write = lambda head, rest, samples=0, **_: [(asked, 0, 0)] if "Two analysts" in rest else Pretend.write(coder, head, rest, samples)
    models = PretendModels(coder, Pretend(thought(DELHI, DELHI)))
    a = Service(db, models=models, saved=SAVED).ask("Which city?")
    assert not a["sure"] and a["ask_back"] == dict(question="Which one?", a="The first", b="The second") and len(a["readings"]) == 2
    text = ask.as_text(a)
    assert "I am not sure" in text and "Which one?" in text and "New Delhi" in text and "Pune" in text
    assert models.log == ["coder", "arctic", "coder"]  # one at a time: the first one comes back to ask
    assert Service(db, models=PretendModels(coder, Pretend(thought(DELHI, DELHI)), together=True), saved=SAVED).ask("?")["ask_back"]


def test_an_extra_column_is_explained_without_the_model(db):
    coder = Pretend(code(*["SELECT name, id FROM city WHERE id = 1"] * 3))
    models = PretendModels(coder, Pretend(thought(DELHI, DELHI)))
    a = Service(db, models=models, saved=SAVED).ask("Which city?")
    assert not a["sure"] and {a["ask_back"]["a"], a["ask_back"]["b"]} == {"name, id", "name"} and models.log == ["coder", "arctic"]
    assert [", ".join(r["columns"]) for r in a["readings"]] == [a["ask_back"]["a"], a["ask_back"]["b"]]


def test_models_take_turns_without_needless_loading(db):
    for together, log in ((False, ["coder", "arctic", "coder"]), (True, ["coder", "arctic"])):
        models = PretendModels(Pretend(code(DELHI, DELHI, DELHI)), Pretend(thought(DELHI, DELHI)), together)
        service = Service(db, models=models, saved=SAVED)
        service.ask("first?")
        service.ask("second?")  # starts with the model that is still in memory
        assert models.log == log


def test_one_model_alone_and_no_query_at_all(db):
    models = PretendModels(Pretend(code(DELHI, PUNE, DELHI)), None)
    a = Service(db, both=False, models=models, saved=SAVED).ask("?", allow="0.3")
    assert a["sure"] and models.log == ["coder"]
    broken = PretendModels(Pretend(code("SELECT nope")), Pretend(thought("SELECT nope")))
    a = Service(db, models=broken, saved=SAVED).ask("?")
    assert not a["sure"] and not a["readings"] and "nope" in a["error"] and ask.as_text(a) == a["error"]
    # Only one of them finds a query that runs: that answer counts, with less trust.
    half = PretendModels(Pretend(code("SELECT nope")), Pretend(thought(DELHI, DELHI)))
    a = Service(db, models=half, saved=SAVED).ask("?")
    assert not a["sure"] and a["readings"][0]["rows"] == [["New Delhi"]]


def test_too_many_tables_and_long_results(db, monkeypatch):
    models = PretendModels(Pretend(code("WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 60) SELECT n FROM r -- all")), None)
    a = Service(db, both=False, models=models, saved=SAVED).ask("?", allow="0.3")
    assert len(a["readings"][0]["rows"]) == 50 and a["readings"][0]["more"] == 10 and a["readings"][0]["columns"] == ["n"]
    monkeypatch.setattr("t2s.service.MOST_TOKENS", 100)
    with pytest.raises(ValueError, match="too many"):
        Service(db, both=False, models=models, saved=SAVED).ask("?")


# --- the scores of the second version ---

def test_scores_never_use_the_database_they_judge():
    rng, dbs = np.random.default_rng(3), np.array([f"db{i % 4}" for i in range(240)])
    questions = []
    for i in range(240):
        sure = rng.random()
        ok = bool(rng.random() < sure)
        questions.append(options(question(group("a", 0.6, sure, ok), group("b", 0.4, 0.0, False))))
    right, sure, given, learned = score.judge(questions, dbs, ONE)
    assert given[0.1].sum() < given[0.2].sum() < given[0.3].sum() < 240 and abs((~right[given[0.2]]).mean() - 0.2) < 0.1
    # Turn all answers of one database around. Its own scores may change, but not how sure we are about it, and not where its line is.
    flipped = [[o | dict(correct=not o["correct"]) for o in q] if d == "db0" else q for q, d in zip(questions, dbs)]
    right2, sure2, given2, learned2 = score.judge(flipped, dbs, ONE)
    mine = dbs == "db0"
    assert (sure[mine] == sure2[mine]).all() and (given[0.2][mine] == given2[0.2][mine]).all() and learned["db0"][1] == learned2["db0"][1]
    assert (learned["db0"][0].model.weights == learned2["db0"][0].model.weights).all()
    assert (right[mine] != right2[mine]).all() and learned["db1"][1] != learned2["db1"][1]
    low, high = questions[int(np.argmin(sure))], questions[int(np.argmax(sure))]
    assert score.refused([("db1", low), ("db1", high), ("db1", [])], learned, 0.2).tolist() == [True, False, True]


# --- the web page ---

@pytest.fixture
def page(db):
    service = Service(db, both=False, models=PretendModels(Pretend(code(DELHI, DELHI, DELHI)), None), saved=SAVED)
    server = ThreadingHTTPServer(("127.0.0.1", 0), web.handler(service))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def post(url, body, **headers):
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, body.encode(), {"Content-Type": "application/json"} | headers))
        return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_web_answers(page):
    code, a = post(page + "/ask", json.dumps(dict(question="Which city is first?")))
    assert code == 200 and a["sure"] and a["readings"][0]["rows"] == [["New Delhi"]] and a["readings"][0]["columns"] == ["name"]
    assert not post(page + "/ask", json.dumps(dict(question="Which?", allow="0.1")))[1]["sure"]
    assert json.loads(urllib.request.urlopen(page + "/about").read()) == dict(database="shop.sqlite", tables=["city", "sale"], models=1)
    assert b"Ask your data" in urllib.request.urlopen(page).read()


@pytest.mark.parametrize("body, headers, code", [
    ('{"question": "x"}', {"Content-Type": "text/plain"}, 403), ('{"question": "x"}', {"Host": "evil.example"}, 403),
    ("not json", {}, 400), ('{"question": ""}', {}, 400), ('{"question": "x", "allow": "2"}', {}, 400), ("[]", {}, 400), ('{"question": "%s"}' % ("x" * 30_000), {}, 400)])
def test_web_refuses(page, body, headers, code):
    assert post(page + "/ask", body, **headers)[0] == code
