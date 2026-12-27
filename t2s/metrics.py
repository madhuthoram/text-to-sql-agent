"""How good is a confidence score? Pure functions, easy to test."""

import numpy as np


def auroc(score, correct):
    """Chance that a right answer gets a higher score than a wrong one (0.5 = useless)."""
    score, correct = np.asarray(score, float), np.asarray(correct, bool)
    good, bad = score[correct], score[~correct]
    if not len(good) or not len(bad):
        return float("nan")
    return float((good[:, None] > bad).mean() + 0.5 * (good[:, None] == bad).mean())


def error_when_answering(score, correct, share):
    """Answer only the `share` most confident questions: what part is wrong?

    Ties at the cut-off are averaged, so the order of the file cannot help.
    """
    score, wrong = np.asarray(score, float), ~np.asarray(correct, bool)
    n = max(1, round(share * len(score)))
    cut = np.sort(score)[::-1][n - 1]
    above, tied = score > cut, score == cut
    need = n - above.sum()
    return float((wrong[above].sum() + need * wrong[tied].mean()) / n)


def area(score, correct):
    """Average error over all answering shares. Lower is better."""
    n = len(score)
    return float(np.mean([error_when_answering(score, correct, k / n) for k in range(1, n + 1)]))


def pick_threshold(score, correct, allowed_error):
    """Lowest threshold that keeps the error at or below the target on this data."""
    score, wrong = np.asarray(score, float), ~np.asarray(correct, bool)
    for t in np.unique(score):
        if wrong[score >= t].mean() <= allowed_error:
            return float(t)
    return float("inf")


def calibration_error(score, correct, bins=10):
    """Average gap between 'I am 80% sure' and really being right 80% of the time."""
    score, correct = np.asarray(score, float), np.asarray(correct, float)
    which = np.minimum((score * bins).astype(int), bins - 1)
    return float(sum((which == b).mean() * abs(score[which == b].mean() - correct[which == b].mean())
                     for b in range(bins) if (which == b).any()))


def interval(fn, *columns, groups=None, rounds=1000, seed=0):
    """95% range of a number if we had drawn different data (bootstrap).

    With groups, whole groups are drawn. Questions about one database are alike, so
    drawing single questions would make the range too narrow.
    """
    rng, columns = np.random.default_rng(seed), [np.asarray(c) for c in columns]
    groups = np.arange(len(columns[0])) if groups is None else np.asarray(groups)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    values = []
    for _ in range(rounds):
        pick = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        values.append(fn(*(c[pick] for c in columns)))
    return tuple(float(v) for v in np.nanpercentile(values, [2.5, 97.5]))
