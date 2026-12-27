"""Score the saved answers. Needs no language model, takes under a minute.

    python evaluate.py results/answers.jsonl results/hidden.jsonl results/control.jsonl

Every confidence number here comes from a model that never saw the database it is
judged on: 11 databases, each one tested with a model trained on the other 10.
Every "95% range" draws whole databases, because questions about one database are alike.
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from t2s.confidence import SIGNALS, Confidence, predict_unseen
from t2s.metrics import area, auroc, calibration_error, error_when_answering, interval, pick_threshold

TARGETS = (0.3, 0.2, 0.1)  # "at most this share of the answers I give may be wrong"
# Questions that can still be answered without the missing column, each with a query that proves it.
STILL_POSSIBLE = Path(__file__).parent / "still_possible.json"


def load(path):
    return [json.loads(line) for line in Path(path).open()] if Path(path).exists() else []


def decide(rows, allowed):
    """For each question: answer or say "not sure"? Everything is chosen on the other databases."""
    dbs = np.array([r["db"] for r in rows])
    right = np.array([r["correct"] for r in rows])
    signals = [r["signals"] for r in rows]
    answer, thresholds = np.zeros(len(rows), bool), {}
    for db in np.unique(dbs):
        other = np.flatnonzero(dbs != db)
        train = [signals[i] for i in other]
        # Pick the threshold from scores that are themselves "unseen", else it is too optimistic.
        t = pick_threshold(predict_unseen(train, right[other], dbs[other]), right[other], allowed)
        model = Confidence().fit(train, right[other])
        here = np.flatnonzero(dbs == db)
        answer[here] = model.predict([signals[i] for i in here]) >= t
        thresholds[str(db)] = (model, t)
    return answer, thresholds


def vote(tries, count, orders=20):
    """What if we had taken only `count` random samples next to the best guess?"""
    right, agree = [], []
    for i in range(orders if 0 < count < len(tries) - 1 else 1):
        chosen = [tries[0], *random.Random(i).sample(tries[1:], count)]
        votes = Counter(t["rows"] for t in chosen if t["rows"])
        if not votes:
            right.append(False)
            agree.append(0.0)
            continue
        top = max(votes.values())
        winner = next(t for t in chosen if t["rows"] and votes[t["rows"]] == top)
        right.append(winner["correct"])
        agree.append(top / len(chosen))
    return right, agree


def pct(x):
    return f"{100 * x:.1f}%"


def refusals(rows, hidden, control, models):
    """How often does it say "not sure" when a needed column is missing, and when it is there?"""
    possible = json.loads(STILL_POSSIBLE.read_text())
    normal = {r["id"]: r for r in rows} | {r["id"]: r for r in control}

    def refuse(r):
        model, t = models[r["db"]]
        return bool(model.predict([r["signals"]])[0] < t)

    asked = [r for r in hidden if r["id"] not in possible]
    pairs = [(r, normal[r["id"]]) for r in asked if r["id"] in normal]
    return dict(missing=[refuse(r) for r in asked], dbs=[r["db"] for r in asked], named=[r["named"] for r in asked],
                pairs=[(refuse(a), refuse(b)) for a, b in pairs], pair_dbs=[a["db"] for a, _ in pairs],
                lucky=sum(r["correct"] and not refuse(r) for r in asked),
                no_query=float(np.mean([r["signals"]["works"] == 0 for r in asked])))


def main(answers, hidden=None, control=None):
    every = load(answers)
    rows = [r for r in every if r["gold_works"]]
    right = np.array([r["correct"] for r in rows])
    dbs = np.array([r["db"] for r in rows])
    signals = [r["signals"] for r in rows]
    n, out = len(rows), {}

    def ranged(fn, *columns, groups=dbs):
        low, high = interval(fn, *columns, groups=groups)
        return [float(fn(*map(np.asarray, columns))), low, high]

    def show(r):
        return f"{pct(r[0])}  ({pct(r[1])} to {pct(r[2])})"

    print(f"{n} questions, {len(set(dbs))} databases ({len(every) - n} left out: their official query does not finish)")
    print("In brackets: 95% range if other databases had been drawn\n")

    print("ACCURACY")
    raw = np.array([r["tries"][0]["correct"] for r in rows])
    out["questions"], out["accuracy"] = n, {}
    for name, x in (("one answer", raw), ("+ repair after an error", [r["correct_first"] for r in rows]), ("+ vote", right),
                    ("  same number of copies too", [r["correct_copies"] for r in rows]),
                    ("  every digit equal", [r["correct_exact"] for r in rows]),
                    ("  old labels", [r["correct_old_labels"] for r in rows]),
                    ("  old labels, every digit", [r["correct_exact_old_labels"] for r in rows])):
        out["accuracy"][name.strip()] = ranged(np.mean, np.array(x))
        print(f"  {name:28} {show(out['accuracy'][name.strip()])}")
    out["gain"] = ranged(lambda a, b: a.mean() - b.mean(), right, raw)
    print("  repair and vote together add {:.1f} points ({:.1f} to {:.1f})".format(*(100 * v for v in out["gain"])))
    old = np.array([r["correct_old_labels"] for r in rows])
    alike = np.array([not r["text_changed"] for r in rows])
    out["judged_differently_by_old_labels"] = dict(all=float((old != right).mean()), same_text=float((old != right)[alike].mean()),
                                                   questions_with_same_text=int(alike.sum()))
    print(f"  judged differently by the old labels: {pct((old != right).mean())} of all questions,"
          f" {pct((old != right)[alike].mean())} of the {alike.sum()} whose wording did not change")

    print("\nDOES IT KNOW WHEN IT IS WRONG?   (0.5 = no idea, 1.0 = always)")
    learned = predict_unseen(signals, right, dbs)
    works = np.array([s["works"] > 0 for s in signals])
    scores = {"learned confidence": learned}
    for k, sign in (("agreement", 1), ("self_check", 1), ("average_logprob", 1), ("lowest_logprob", 1), ("sql_length", -1)):
        x = np.array([sign * s.get(k, 0.0) for s in signals])
        scores[k] = np.where(works, x, x.min() - 1)
    scores["learned, with 'no rows'"] = predict_unseen(signals, right, dbs, SIGNALS + ["no_rows"])
    out["knows"] = {}
    for name, x in scores.items():
        a = ranged(auroc, x, right)
        out["knows"][name] = dict(auroc=a, area=area(x, right))
        print(f"  {name:24} AUROC {a[0]:.3f} ({a[1]:.3f} to {a[2]:.3f})   average error {pct(area(x, right))}")
    print("  (the last line is too good: in this benchmark an empty answer is never right, so 'no rows' gives it away)")
    single = max((k for k in scores if not k.startswith("learned")), key=lambda k: out["knows"][k]["auroc"][0])
    out["learned_minus_best_single"] = [single, *ranged(lambda a, b, y: auroc(a, y) - auroc(b, y), learned, scores[single], right)]
    print("  learned minus best single signal ({}): {:+.3f} ({:+.3f} to {:+.3f})".format(*out["learned_minus_best_single"]))
    out["calibration_error"] = calibration_error(learned, right)
    out["weights"] = Confidence().fit(signals, right).explain()
    print(f"  average gap between promised and real accuracy: {100 * out['calibration_error']:.1f} points")
    print(f"  weights: {out['weights']}")

    print("\nIF IT ANSWERS ONLY THE QUESTIONS IT IS MOST SURE ABOUT")
    out["curve"] = {}
    for share in (1.0, 0.8, 0.6, 0.4, 0.2):
        out["curve"][str(share)] = ranged(lambda s, y: error_when_answering(s, y, share), learned, right)
        print(f"  answers {pct(share):>6}: wrong {show(out['curve'][str(share)])}")

    print("\nWITH A THRESHOLD CHOSEN ON OTHER DATABASES")
    missing, normal = (load(p) if p else [] for p in (hidden, control))
    out["targets"], out["impossible"] = {}, {}
    for target in TARGETS:
        answer, models = decide(rows, target)
        wrong = ranged(lambda a, y: (~y[a]).mean() if a.any() else np.nan, answer, right)
        per_db = {str(d): float((~right[answer & (dbs == d)]).mean()) for d in np.unique(dbs) if (answer & (dbs == d)).sum() >= 5}
        worst = max(per_db, key=per_db.get, default=None)
        entry = dict(answered=float(answer.mean()), wrong=wrong, right_answers_kept=float(answer[right].mean()),
                     wrong_answers_refused=float((~answer[~right]).mean()), worst_database=[worst, per_db.get(worst)])
        out["targets"][str(target)] = entry
        print(f"  allow {pct(target):>5} wrong: answers {pct(entry['answered'])}; of those wrong {show(wrong)};"
              f" worst database {worst} {pct(per_db.get(worst, 0))}\n      keeps {pct(entry['right_answers_kept'])} of its right answers,"
              f" refuses {pct(entry['wrong_answers_refused'])} of its wrong ones")
        if missing:
            r = refusals(rows, missing, normal, models)
            named, refused = np.array(r["named"], bool), np.array(r["missing"])
            pairs = np.array(r["pairs"])
            result = dict(asked=len(refused), refused=ranged(np.mean, refused, groups=r["dbs"]),
                          refused_when_question_names_it=float(refused[named].mean()), named=int(named.sum()),
                          refused_when_not_named=float(refused[~named].mean()), answered_right_by_luck=r["lucky"],
                          no_query_ran=r["no_query"], pairs=len(pairs),
                          pair_missing=ranged(np.mean, pairs[:, 0], groups=r["pair_dbs"]),
                          pair_present=ranged(np.mean, pairs[:, 1], groups=r["pair_dbs"]))
            out["impossible"][str(target)] = result
            print(f"      a needed column is missing ({len(refused)} questions): refuses {show(result['refused'])}"
                  f"; {pct(result['refused_when_not_named'])} when the question does not name the column"
                  f"\n      same {len(pairs)} questions with the column there: refuses {show(result['pair_present'])}")
    if missing:
        print(f"  (no query ran at all for {pct(result['no_query_ran'])} of the questions with a missing column)")

    print("\nHOW MANY SAMPLES ARE NEEDED?   (repair not included)")
    out["samples"], per_question = {}, {}
    for k in (0, 1, 2, 4, 6, 8):
        votes = [vote(r["tries"], k) for r in rows]
        per_question[k] = np.array([np.mean(v[0]) for v in votes])
        runs = max(len(v[0]) for v in votes)
        a = float(np.mean([auroc([v[1][i % len(v[1])] for v in votes], [v[0][i % len(v[0])] for v in votes]) for i in range(runs)]))
        out["samples"][k] = dict(accuracy=ranged(np.mean, per_question[k]), auroc=a)
        print(f"  {k} samples: accuracy {show(out['samples'][k]['accuracy'])}, AUROC of agreement {a:.3f}")
    out["samples_8_minus_2"] = ranged(lambda a, b: a.mean() - b.mean(), per_question[8], per_question[2])
    print("  8 samples instead of 2 add {:.1f} points ({:.1f} to {:.1f})".format(*(100 * v for v in out["samples_8_minus_2"])))

    print("\nBY DIFFICULTY AND DATABASE")
    for key in ("difficulty", "db"):
        out[key] = {}
        for g in sorted({r[key] for r in rows}):
            m = np.array([r[key] == g for r in rows])
            out[key][g] = [int(m.sum()), float(right[m].mean())]
            print(f"  {g:26} {m.sum():4} questions, {pct(right[m].mean())} right")
    out["median_seconds"] = float(np.median([r["seconds"] for r in rows]))
    print(f"\nTypical time for one question: {out['median_seconds']:.0f} s")
    Path(answers).with_name("summary.json").write_text(json.dumps(out, indent=1))
    limit = {str(t): pick_threshold(learned, right, t) for t in TARGETS}
    Path(answers).with_name("confidence.json").write_text(
        json.dumps({**Confidence().fit(signals, right).save(), "thresholds": limit}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
