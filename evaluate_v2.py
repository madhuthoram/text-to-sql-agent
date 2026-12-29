"""Score the second version against the first one. Needs no language model, takes about a minute.

    python evaluate_v2.py results/answers.jsonl results/v2

The rules are in results/v2/PLAN.md. As in evaluate.py, everything that is learned (how to choose among the answers, how sure to be, where
to draw the line) is learned on the other 10 databases, and every range draws whole databases."""

import json
import sys
from pathlib import Path

import numpy as np

from evaluate import STILL_POSSIBLE, TARGETS, load, pct
from t2s.metrics import area, auroc, calibration_error, interval, pick_threshold
from t2s.pick import ONE, TWO, Picker, options, options_of_two, pick_unseen

SETTINGS = {"coder": {"coder": 8}, "both": {"coder": 8, "arctic": 2}}  # which models, and how many extra tries


def as_option(row):
    """The first version offers one answer per question: the winner of the vote, with its eight signals."""
    return [row["signals"] | dict(correct=row["correct"])] if row["signals"]["works"] else []


def judge(questions, dbs, names):
    """Returns (right, sure, {allowed: answers it?}, {db: (picker, {allowed: threshold})})."""
    right, sure = pick_unseen(questions, dbs, names)
    given, learned = {t: np.zeros(len(dbs), bool) for t in TARGETS}, {}
    for db in np.unique(dbs):
        other = np.flatnonzero(dbs != db)
        train = [questions[i] for i in other]
        seen_right, seen_sure = pick_unseen(train, dbs[other], names)  # as unseen as in real use
        limits = {t: pick_threshold(seen_sure, seen_right, t) for t in TARGETS}
        learned[str(db)] = Picker(names).fit(train), limits
        for t in TARGETS:
            given[t][dbs == db] = sure[dbs == db] >= limits[t]
    return right, sure, given, learned


def refused(rows, learned, allowed):
    """rows: [(db, options)]"""
    out = []
    for db, question in rows:
        picker, limits = learned[db]
        out.append(picker.pick(question)[1] < limits[allowed])
    return np.array(out)


def main(first, folder):
    folder = Path(folder)
    from t2s.confidence import SIGNALS
    runs = {name: {r["id"]: r for r in load(folder / f"{name}.jsonl")} for name in ("coder", "arctic")}
    old = {r["id"]: r for r in load(first) if r["gold_works"]}
    ids = sorted(set(old) & set(runs["coder"]) & set(runs["arctic"]), key=lambda i: (old[i]["db"], int(i)))
    assert len(ids) == len(old), f"only {len(ids)} of {len(old)} questions are answered by both models"
    dbs = np.array([old[i]["db"] for i in ids])
    A, B = ([runs[m][i] for i in ids] for m in ("coder", "arctic"))
    systems = {
        "first version": ([as_option(old[i]) for i in ids], SIGNALS),
        "first model, new choosing": ([options(r) for r in A], ONE),
        "new model alone": ([options(r) for r in B], ONE),
        "second version (both)": ([options_of_two(a, b) for a, b in zip(A, B)], TWO)}
    results = {name: judge(q, dbs, names) for name, (q, names) in systems.items()}
    base, out = results["first version"], {}

    def ranged(fn, *columns, groups=dbs):
        return [float(fn(*map(np.asarray, columns))), *interval(fn, *columns, groups=groups)]

    def show(r, sign=""):
        return f"{100 * r[0]:{sign}.1f} ({100 * r[1]:{sign}.1f} to {100 * r[2]:{sign}.1f})"

    print(f"{len(ids)} questions, {len(set(dbs))} databases. In brackets: 95% range if other databases had been drawn\n")
    for name, (right, sure, given, _) in results.items():
        e = out[name] = dict(right=ranged(np.mean, right), average_error=ranged(lambda s, r: area(s, r), sure, right), knows=ranged(auroc, sure, right),
                             calibration_error=calibration_error(sure, right), targets={})
        print(f"{name.upper()}\n  right when it answers everything {show(e['right'])}\n  average error {show(e['average_error'])}, knows when it is wrong"
              f" {e['knows'][0]:.3f} ({e['knows'][1]:.3f} to {e['knows'][2]:.3f}), promised and real accuracy differ by {100 * e['calibration_error']:.1f}")
        for t in TARGETS:
            a = given[t]
            wrong = lambda a, r: (~r[a]).mean() if a.any() else np.nan
            per_db = {str(d): float((~right[a & (dbs == d)]).mean()) for d in np.unique(dbs) if (a & (dbs == d)).sum() >= 5}
            worst = max(per_db, key=per_db.get, default=None)
            x = e["targets"][str(t)] = dict(answered=ranged(np.mean, a), wrong=ranged(wrong, a, right), right_answers_kept=float(a[right].mean()),
                                            wrong_answers_stopped=float((~a[~right]).mean()), worst_database=[worst, per_db.get(worst)])
            print(f"  allow {pct(t):>5} wrong: answers {show(x['answered'])}, of these wrong {show(x['wrong'])}; keeps {pct(x['right_answers_kept'])} of the"
                  f" right answers, stops {pct(x['wrong_answers_stopped'])} of the wrong ones; worst: {worst} {pct(per_db.get(worst, 0))}")
        if name != "first version":
            e["against_first"] = dict(
                right=ranged(lambda a, b: a.mean() - b.mean(), right, base[0]),
                average_error=ranged(lambda s, r, s0, r0: area(s, r) - area(s0, r0), sure, right, base[1], base[0]),
                answered={str(t): ranged(lambda a, b: a.mean() - b.mean(), given[t], base[2][t]) for t in TARGETS})
            print("  against the first version, in points: right {}, average error {}, answered at 20% {}".format(
                *(show(x, "+") for x in (e["against_first"]["right"], e["against_first"]["average_error"], e["against_first"]["answered"]["0.2"]))))
        print()

    # If it is not sure, it shows up to three readings. How often is the right one among them?
    questions = systems["second version (both)"][0]
    right, sure, given, learned = results["second version (both)"]
    unsure = np.flatnonzero(~given[0.2])
    ranked = {i: sorted(questions[i], key=lambda o, p=learned[str(dbs[i])][0]: -p.model.predict([o])[0]) for i in unsure}
    out["shown_when_unsure"] = {str(k): float(np.mean([any(o["correct"] for o in ranked[i][:k]) for i in unsure])) for k in (1, 2, 3)}
    print(f"NOT SURE at 20%: {len(unsure)} questions. The right answer is the first reading in {pct(out['shown_when_unsure']['1'])},"
          f" among the first two in {pct(out['shown_when_unsure']['2'])}, among three in {pct(out['shown_when_unsure']['3'])}\n")
    out["any_try_right"] = float(np.mean([any(o["correct"] for o in q) for q in questions]))
    print(f"At least one different answer was right: {pct(out['any_try_right'])}")

    # A needed column is missing.
    hidden, control = ([{r["id"]: r for r in load(folder / f"{m}_{kind}.jsonl")} for m in ("coder", "arctic")] for kind in ("hidden", "control"))
    if all(hidden) and all(control):
        possible, asked = json.loads(STILL_POSSIBLE.read_text()), []
        for i in sorted(set(hidden[0]) & set(hidden[1]), key=int):
            a, b = (control[k].get(i) or runs[m].get(i) for k, m in enumerate(("coder", "arctic")))
            if i not in possible and a and b:
                asked.append((hidden[0][i]["db"], options_of_two(hidden[0][i], hidden[1][i]), options_of_two(a, b)))
        groups = [d for d, _, _ in asked]
        out["missing_column"] = {}
        for t in TARGETS:
            gone, there = refused([(d, h) for d, h, _ in asked], learned, t), refused([(d, c) for d, _, c in asked], learned, t)
            e = out["missing_column"][str(t)] = dict(questions=len(asked), refused_missing=ranged(np.mean, gone, groups=groups), refused_present=ranged(np.mean, there, groups=groups))
            print(f"  allow {pct(t)}: a needed column is missing ({len(asked)} questions): not sure {show(e['refused_missing'])}; column there: {show(e['refused_present'])}")

    print("\nBY DATABASE: right, first version and second version")
    out["by_database"] = {str(d): [int((dbs == d).sum()), float(base[0][dbs == d].mean()), float(right[dbs == d].mean())] for d in np.unique(dbs)}
    for d, (n, x, y) in out["by_database"].items():
        print(f"  {d:26} {n:4} questions  {pct(x):>6}  {pct(y):>6}")
    levels = np.array([old[i]["difficulty"] for i in ids])
    out["by_difficulty"] = {str(d): [int((levels == d).sum()), float(base[0][levels == d].mean()), float(right[levels == d].mean())] for d in np.unique(levels)}
    for d, (n, x, y) in out["by_difficulty"].items():
        print(f"  {d:26} {n:4} questions  {pct(x):>6}  {pct(y):>6}")
    out["median_seconds"] = float(np.median([a["seconds"] + b["seconds"] for a, b in zip(A, B)]))
    print(f"\nTypical time for one question, both models: {out['median_seconds']:.0f} s")

    (folder / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    saved = {}
    for name, system in (("coder", "first model, new choosing"), ("both", "second version (both)")):
        q, names = systems[system]
        limits = {str(t): pick_threshold(results[system][1], results[system][0], t) for t in TARGETS}
        saved[name] = dict(samples=SETTINGS[name], **Picker(names).fit(q).model.save(), thresholds=limits)
    (folder / "picker.json").write_text(json.dumps(saved, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
