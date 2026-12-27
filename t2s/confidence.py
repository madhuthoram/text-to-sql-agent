"""Turn the agent's signals into one number: the chance that the answer is right.

This is plain logistic regression in a few lines of numpy, so every weight can
be read and explained.
"""

import numpy as np

# "no_rows" (the query found nothing) is saved too, but left out on purpose: no correct answer in the
# benchmark is empty, so there it always means "wrong". In real life "nothing found" is often right.
SIGNALS = ["agreement", "different_answers", "broken_share", "self_check", "average_logprob",
           "lowest_logprob", "repaired", "sql_length"]


class Confidence:
    def __init__(self, names=SIGNALS, penalty=1.0):
        self.names, self.penalty = list(names), penalty

    def _table(self, all_signals):
        return np.array([[s.get(k, 0.0) for k in self.names] for s in all_signals], float)

    def fit(self, all_signals, correct):
        works = np.array([s["works"] > 0 for s in all_signals])
        x, y = self._table(all_signals)[works], np.asarray(correct, float)[works]
        self.mean, self.std = x.mean(0), x.std(0) + 1e-9
        x = np.c_[np.ones(len(x)), (x - self.mean) / self.std]
        ridge = np.diag([1e-6] + [self.penalty] * (x.shape[1] - 1))
        w = np.zeros(x.shape[1])
        for _ in range(50):  # Newton's method
            p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
            step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + ridge, x.T @ (y - p) - ridge @ w)
            w += step
            if np.abs(step).max() < 1e-8:
                break
        self.weights = w
        return self

    def predict(self, all_signals):
        z = np.c_[np.ones(len(all_signals)), (self._table(all_signals) - self.mean) / self.std] @ self.weights
        works = np.array([s["works"] > 0 for s in all_signals])
        return np.where(works, 1 / (1 + np.exp(-np.clip(z, -30, 30))), 0.0)  # no working query: no confidence

    def explain(self):
        return dict(sorted(zip(self.names, self.weights[1:].round(2).tolist()), key=lambda kv: -abs(kv[1])))

    def save(self):
        return {"names": self.names, "weights": self.weights.tolist(), "mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def load(cls, saved):
        c = cls(saved["names"])
        c.weights, c.mean, c.std = (np.array(saved[k]) for k in ("weights", "mean", "std"))
        return c


def predict_unseen(all_signals, correct, groups, names=SIGNALS):
    """Score each database with a model that never saw any question about it."""
    out, groups, correct = np.zeros(len(groups)), np.asarray(groups), np.asarray(correct)
    for g in np.unique(groups):
        test = groups == g
        train = [s for s, t in zip(all_signals, test) if not t]
        out[test] = Confidence(names).fit(train, correct[~test]).predict([s for s, t in zip(all_signals, test) if t])
    return out
