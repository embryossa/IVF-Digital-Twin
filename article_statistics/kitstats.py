# Copyright 2025-2026 Sergei Sergeev
# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
# Commercial use requires a separate license: see COMMERCIAL-LICENSE.md
"""Statistics used by reproduce_article.py: AUC, Brier score, O/E, calibration and bootstrap intervals.

Intervals are percentile intervals of 2,000 resamples with fixed seeds. Predictions are held fixed.
Where a patient code is given, patients are resampled with all their transfers."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import rankdata

B = 2000


def clip_logit(p, eps=1e-6):
    return logit(np.clip(np.asarray(p, float), eps, 1 - eps))


def auc(y, p):
    """Mann-Whitney AUC with mid-ranks for ties."""
    y = np.asarray(y)
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def interval(v, point):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(point), *map(float, np.percentile(v, [2.5, 97.5]))]


def slope(y, p):
    """Slope of a logistic regression of the outcome on the logit of the prediction."""
    y = np.asarray(y, float)
    X = np.c_[np.ones(len(y)), clip_logit(p)]
    b = np.zeros(2)
    for _ in range(200):
        q = expit(X @ b)
        step = np.linalg.solve((X.T * (q * (1 - q))) @ X, X.T @ (y - q))
        b += step / max(1.0, np.abs(step).max() / 5)
        if np.abs(step).max() < 1e-10:
            break
    return float(b[1])


def shift(y, p, bound=60):
    """Intercept on the logit scale, slope fixed at one, that equates expected and observed events."""
    z = clip_logit(p)
    return brentq(lambda a: expit(z + a).sum() - np.sum(y), -bound, bound)


def replicates(y, cols, group=None, strata=None, seed=7331):
    """Resampling weights applied to every column at once. Returns {name: array(B+1, 3)} with
    AUC, Brier score and O/E; row 0 is the original sample."""
    n = len(y)
    gen = np.random.default_rng(seed)
    ix = np.unique(group, return_inverse=True)[1] if group is not None else np.arange(n)
    k = ix.max() + 1
    sets = (
        [np.arange(k)]
        if strata is None
        else [np.unique(ix[strata == s]) for s in np.unique(strata)]
    )
    order = {}
    for m, p in cols.items():
        ii = np.argsort(p, kind="stable")
        order[m] = ii, np.r_[0, np.flatnonzero(np.diff(p[ii])) + 1]
    out = {m: [] for m in cols}
    for b in range(0, B, 100):
        q = np.zeros((100, k))
        for h in sets:
            q[:, h] = gen.multinomial(len(h), np.ones(len(h)) / len(h), 100)
        w = q[:, ix]
        if b == 0:
            w = np.vstack((np.ones(n), w))
        den, ev = w.sum(1), w @ y
        for m, p in cols.items():
            ii, cut = order[m]
            u = w[:, ii]
            pos = np.add.reduceat(u * y[ii], cut, axis=1)
            neg = np.add.reduceat(u * (1 - y[ii]), cut, axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                a = (pos * (np.cumsum(neg, 1) - 0.5 * neg)).sum(1) / (ev * (den - ev))
                out[m].append(np.stack((a, w @ ((y - p) ** 2) / den, ev / (w @ p)), 1))
    return {m: np.concatenate(v) for m, v in out.items()}


def compare(y, cols, group=None, ref=None, strata=None, seed=7331):
    """AUC, Brier score and O/E with intervals; paired differences from `ref` on the same resamples."""
    y = np.asarray(y, float)
    cols = {k: np.asarray(v, float) for k, v in cols.items()}
    r = replicates(y, cols, group, strata, seed)
    out = {}
    for m, a in r.items():
        out[m] = {k: interval(a[1:, j], a[0, j]) for j, k in enumerate(("auc", "brier", "oe"))}
        if ref and m != ref:
            d = a - r[ref]
            out[m]["dauc"], out[m]["dbrier"] = (
                interval(d[1:, 0], d[0, 0]),
                interval(d[1:, 1], d[0, 1]),
            )
    return out


def within_center(y, cols, center):
    """Center-specific results and the AUC averaged over centers with weights equal to cycle counts."""
    y = np.asarray(y, float)
    reps = {m: [] for m in cols}
    size = []
    by = {}
    for slot, c in enumerate(np.unique(center)):
        g = center == c
        v = replicates(
            y[g], {m: np.asarray(p, float)[g] for m, p in cols.items()}, seed=7211 + slot
        )
        size.append(g.sum())
        by[c] = {
            m: {k: interval(v[m][1:, j], v[m][0, j]) for j, k in enumerate(("auc", "brier", "oe"))}
            for m in cols
        }
        for m in cols:
            reps[m].append(v[m][:, 0])
    w = {m: np.average(np.array(a), axis=0, weights=size) for m, a in reps.items()}
    return {m: interval(a[1:], a[0]) for m, a in w.items()}, by


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, c - h, c + h]


def ols_last(X, y):
    """Last coefficient of a least-squares fit with HC3 standard error and normal interval."""
    from scipy.stats import norm

    R = np.linalg.pinv(X)
    b = R @ y
    h = (R.T * X).sum(1)
    e = (y - X @ b) / (1 - h)
    se = np.linalg.norm(R[-1] * e)
    return [
        b[-1],
        b[-1] - 1.95996398454 * se,
        b[-1] + 1.95996398454 * se,
        2 * norm.sf(abs(b[-1] / se)),
    ]
