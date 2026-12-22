#!/usr/bin/env python3
# Copyright 2025-2026 Sergei Sergeev
# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
# Commercial use requires a separate license: see COMMERCIAL-LICENSE.md
"""Recalculates the statistics of CSBJ-D-26-01200 from the de-identified analysis tables and compares
each value with the number printed in the article (article_values.csv).

    python reproduce_article.py --tables <folder> --report <folder>

The analysis tables contain patient-level records and are not public; their columns are described in
DATA_SCHEMA.md. make_example_tables.py writes random tables with the same columns, which show that the
code runs but cannot reproduce the published values. The author-side report is in author_report/."""

import argparse, itertools, re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from kitstats import (
    B,
    auc,
    clip_logit,
    compare,
    interval,
    ols_last,
    shift,
    slope,
    wilson,
    within_center,
)

warnings.filterwarnings("ignore")
R = {}  # identifier -> list of calculated numbers


def put(key, *v):
    R[key] = [
        float(q)
        for q in np.ravel(
            np.array([np.ravel(x) for x in v], dtype=object).tolist()
            if len(v) == 1
            else np.concatenate([np.ravel(x) for x in v])
        )
    ]


def triple(key, res, names=("auc", "brier", "oe")):
    for n in names:
        put(f"{key}.{n}", res[n])


# ------------------------------------------------------------------ four-center emulation (release 7.0)
def four_center(d):
    y = d.pregnancy.to_numpy(int)
    c = d.center.to_numpy()
    put("AD.n", len(d))
    put("AD.events", y.sum())
    groups = [
        ["dt", "kat", "tabpfn", "laya", "kan", "ft", "sim_transfer"],
        ["laya_unknown", "laya_fields", "sim_cycle"],
        ["diffusion"],
    ]
    for g in groups:
        pooled = compare(y, {m: d[m] for m in g}, strata=c)
        within, by = within_center(y, {m: d[m] for m in g}, c)
        for m in g:
            put(f"AD.{m}.pooled", pooled[m]["auc"])
            put(f"AD.{m}.within", within[m])
            put(f"AD.{m}.brier", pooled[m]["brier"])
            put(f"AD.{m}.gap", pooled[m]["auc"][0] - within[m][0])
        if "dt" in g:
            for k in by:
                put(f"AD.center.{k}.n", (c == k).sum())
                put(f"AD.center.{k}.events", y[c == k].sum())
                triple(f"AD.center.{k}", by[k]["dt"])
    h = d[d.graph.notna()]
    hy = h.pregnancy.to_numpy(int)
    hc = h.center.to_numpy()
    pg = compare(hy, {"graph": h.graph}, strata=hc)["graph"]
    wg = within_center(hy, {"graph": h.graph}, hc)[0]["graph"]
    put("AD.graph.n", len(h))
    put("AD.graph.events", hy.sum())
    put("AD.graph.pooled", pg["auc"])
    put("AD.graph.within", wg)
    put("AD.graph.brier", pg["brier"])
    put("AD.graph.gap", pg["auc"][0] - wg[0])
    # pooled minus within-center AUC of the same predictions, paired resamples within center
    gen = np.random.default_rng(1117)
    idx = [np.flatnonzero(c == k) for k in np.unique(c)]
    p = d.dt.to_numpy()
    diff = []

    def wauc(yy, pp, w):
        ii = np.argsort(pp, kind="stable")
        cut = np.r_[0, np.flatnonzero(np.diff(pp[ii])) + 1]
        u = w[:, ii]
        pos = np.add.reduceat(u * yy[ii], cut, axis=1)
        neg = np.add.reduceat(u * (1 - yy[ii]), cut, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (pos * (np.cumsum(neg, 1) - 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))

    for _ in range(20):
        w = np.zeros((100, len(y)))
        for g in idx:
            w[:, g] = gen.multinomial(len(g), np.ones(len(g)) / len(g), 100)
        diff.append(wauc(y, p, w) - sum(len(g) * wauc(y[g], p[g], w[:, g]) for g in idx) / len(y))
    put("AD.pooled_minus_within", interval(np.concatenate(diff), R["AD.dt.gap"][0]))
    # exclusions
    for name, keep in (
        ("no_graph_match", ~d.match_graph),
        ("no_context_match", ~d.match_context),
        ("no_match", ~(d.match_graph | d.match_context)),
        ("no_C", d.center.ne("C")),
        ("A_B", d.center.isin(["A", "B"])),
        ("no_B_age35", ~(d.center.eq("B") & d.age.eq(35))),
    ):
        g = d[keep]
        gy = g.pregnancy.to_numpy(int)
        gc = g.center.to_numpy()
        put(f"AD.{name}.n", len(g))
        put(f"AD.{name}.events", gy.sum())
        put(f"AD.{name}.within", within_center(gy, {"dt": g.dt}, gc)[0]["dt"])
        put(f"AD.{name}.brier", compare(gy, {"dt": g.dt}, strata=gc)["dt"]["brier"])
    # regression and boosting refitted within the cohort, three repeats of ten folds
    X = d[["age", "attempt", "follicles", "oocytes", "mii"]]
    X = X.loc[:, X.notna().all()].to_numpy(float)
    P = np.zeros((len(d), 2))
    for tr, te in RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42).split(X, y):
        for j, m in enumerate(
            (
                make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
                HistGradientBoostingClassifier(random_state=42),
            )
        ):
            P[te, j] += m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] / 3
    cols = {"refit_lr": P[:, 0], "refit_gb": P[:, 1]}
    q = compare(y, cols, strata=c)
    w, _ = within_center(y, cols, c)
    for m in cols:
        put(f"AD.{m}.pooled", q[m]["auc"])
        put(f"AD.{m}.within", w[m])
        put(f"AD.{m}.brier", q[m]["brier"])
    # calibration, provenance and recording
    b = pd.qcut(pd.Series(p), 10, labels=False, duplicates="drop").to_numpy()
    put(
        "AD.ece", sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(10))
    )
    put("AD.slope", slope(y, p))
    put("AD.defaults", [(d.amh == 2).sum(), (d.afc == 12).sum(), (d.bmi == 23).sum()])
    put("AD.age35_B", [((c == "B") & (d.age == 35)).sum(), (c == "B").sum()])
    put(
        "AD.zero_width_intervals",
        [
            ((d.tab_high - d.tab_low).abs() < 1e-9).sum(),
            (((d.tab_high - d.tab_low).abs() < 1e-9) & (c == "A")).sum(),
        ],
    )
    rate = [100 * y[c == k].mean() for k in "ABCD"]
    mean = [100 * p[c == k].mean() for k in "ABCD"]
    put("AD.rate_range", min(rate), max(rate))
    put("AD.mean_dt_range", min(mean), max(mean))
    # agreement of DT and TabPFN
    t = d.tabpfn.to_numpy()
    df = 100 * (p - t)
    mid = 50 * (p + t)
    sd = df.std(ddof=1)
    n = len(df)
    se = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    put("BA.mean", df.mean(), df.mean() - se, df.mean() + se)
    put("BA.limits", df.mean() - 1.96 * sd, df.mean() + 1.96 * sd)
    put("BA.percentile_limits", np.percentile(df, [2.5, 97.5]))
    put("BA.median_abs", np.median(abs(df)))
    put("BA.share_over_10", (abs(df) > 10).mean())
    put("BA.share_over_20", (abs(df) > 20).mean())
    cm = [df[c == k].mean() for k in "ABCD"]
    put("BA.center_range", min(cm), max(cm))
    put("BA.slope_A", stats.linregress(mid[c == "A"], df[c == "A"]).slope)
    put("BA.slope_B", stats.linregress(mid[c == "B"], df[c == "B"]).slope)
    D = pd.get_dummies(d.center).to_numpy(float)
    XX = np.c_[y, D]
    beta = np.linalg.lstsq(XX, df, rcond=None)[0]
    res = df - XX @ beta
    v = res @ res / (n - 5) * np.linalg.inv(XX.T @ XX)[0, 0]
    put("BA.outcome_effect", beta[0], 2 * stats.t.sf(abs(beta[0]) / np.sqrt(v), n - 5))
    gap = d.dt.sub(d.tabpfn).abs()
    ter = gap.groupby(d.center).transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=False)
    )
    put("DIS.brier_dt", [np.mean((y - p)[ter == i] ** 2) for i in (0, 2)])
    put("DIS.brier_tabpfn", [np.mean((y - t)[ter == i] ** 2) for i in (0, 2)])
    u = (p + t) / 2
    g10 = 10 * abs(p - t)
    err = {"dt": (y - p) ** 2, "tabpfn": (y - t) ** 2, "mean": (y - u) ** 2}
    for a, Z in (
        ("center", D),
        ("mid", np.c_[D, u]),
        ("mid2", np.c_[D, u, u * u]),
        ("center_mid2", np.c_[D, D * u[:, None], D * u[:, None] ** 2]),
    ):
        for e in err:
            r = ols_last(np.c_[Z, g10], err[e])
            put(f"DIS.{a}.{e}", r[:3])
            put(f"DIS.{a}.{e}.p", r[3])
    # dependence of the fused sources and of six layers
    L = np.c_[clip_logit(d.sim_cycle), clip_logit(d.kat), clip_logit(d.graph.fillna(0.5))]
    ok = d.graph.notna().to_numpy()
    R_ = np.corrcoef(L[ok].T)
    lam = np.linalg.eigvalsh(R_)
    put("DEP.correlations", R_[0, 1], R_[0, 2], R_[1, 2])
    put("DEP.effective_number", lam.sum() ** 2 / (lam**2).sum())
    # outcome level between centers
    band = pd.cut(100 * u, [0, 40, 60, 100], labels=["low", "mid", "high"], right=False)
    hi = band == "high"
    put("BAND.n", hi.sum())
    for k in "ABCD":
        s = hi & (c == k)
        put(f"BAND.high.{k}", 100 * y[s].mean(), s.sum())
    put(
        "BAND.high.mean_range",
        100 * min(u[hi & (c == k)].mean() for k in "ABCD"),
        100 * max(u[hi & (c == k)].mean() for k in "ABCD"),
    )
    for b_ in ("low", "mid"):
        tb = np.array(
            [
                [y[(band == b_) & (c == k)].sum(), (1 - y[(band == b_) & (c == k)]).sum()]
                for k in "ABCD"
                if ((band == b_) & (c == k)).sum() >= 10
            ]
        )
        put(f"BAND.{b_}.p", stats.chi2_contingency(tb)[1])

    def fit(X):
        f = lambda b: np.sum(np.logaddexp(0, X @ b) - y * (X @ b))
        r = minimize(
            f,
            np.zeros(X.shape[1]),
            jac=lambda b: X.T @ (expit(X @ b) - y),
            method="BFGS",
            options=dict(gtol=1e-8, maxiter=2000),
        )
        return -r.fun, r.x

    one = np.ones((len(y), 1))
    lp = clip_logit(u)[:, None]
    put("BAND.lr_chi2", 2 * (fit(np.c_[lp, D])[0] - fit(np.c_[one, lp])[0]))
    xd = clip_logit(p)[:, None]
    l0 = fit(one)[0]
    lc, bc = fit(D)
    ld, _ = fit(np.c_[one, xd])
    lb, bb = fit(np.c_[D, xd])

    def tau(b, X):
        q = expit(X @ b)
        V = np.diag(np.linalg.inv(X.T @ (X * (q * (1 - q))[:, None])))[:4]
        w = 1 / V
        e = b[:4]
        mu = (w * e).sum() / w.sum()
        return max(0.0, ((w * (e - mu) ** 2).sum() - 3) / (w.sum() - (w**2).sum() / w.sum()))

    t0, t1 = tau(bc, D), tau(bb, np.c_[D, xd])
    put("VAR.tau2", t0)
    put("VAR.icc", t0 / (t0 + np.pi**2 / 3))
    put("VAR.tau2_adjusted", t1)
    put("VAR.reduction_percent", 100 * (1 - t1 / t0))
    put("VAR.dt_within", np.mean([np.var(bb[-1] * xd[c == k]) for k in "ABCD"]))
    put("VAR.mcfadden", 1 - lc / l0, 1 - ld / l0, 1 - lb / l0)
    put("VAR.auc_center_rate", auc(y, pd.Series(y).groupby(c).transform("mean")))
    fold = np.random.default_rng(20261017).integers(0, 5, len(y))
    pc = np.empty(len(y))
    for f in range(5):
        for k in "ABCD":
            tr, te = (fold != f) & (c == k), (fold == f) & (c == k)
            if te.any():
                pc[te] = expit(clip_logit(p[te]) + shift(y[tr], p[tr], 10))
    put("VAR.auc_center_intercept", auc(y, pc))
    for k in "AC":
        s = c == k
        put(
            f"VAR.brier_{k}",
            np.mean((p[s] - y[s]) ** 2),
            np.mean((expit(clip_logit(p[s]) + shift(y[s], p[s], 10)) - y[s]) ** 2),
        )
    sl = [slope(y[c == k], p[c == k]) for k in "ABC"]
    put("VAR.slope_range", min(sl), max(sl))
    for k in "BAC":
        q = y[c == k].mean()
        put(f"VAR.binomial_n_{k}", round(1.2815515655446004**2 * (1 - q) / (q * 0.01)))
    # standardized differences against one A-D reference
    v = ["age", "attempt", "oocytes", "mii", "zygotes", "blastocysts", "good_blastocysts"]
    for k in "ABCD":
        put(f"SMD.{k}", [(d.loc[c == k, i].mean() - d[i].mean()) / d[i].std() for i in v])


def laya_development(d):
    r = compare(d.pregnancy, {"laya": d.laya, "kan": d.kan})
    put("LAYA.n", len(d))
    for m in r:
        triple(f"LAYA.{m}", r[m])


# ------------------------------------------------------------------ center D (release 7.1)
def center_d(d, e, s):
    y = d.pregnancy.to_numpy(int)
    put("D.n", len(d))
    put("D.events", y.sum())
    for m in ("dt", "layer7", "sim_transfer", "kat", "graph", "diffusion", "retrieval_dt"):
        triple(f"D.{m}", compare(y, {m: d[m]})[m])
    rng = np.random.default_rng(
        0
    )  # intervals of the original analysis (Table S8): outcome-stratified resamples
    for m in (
        "dt",
        "layer7",
        "sim_transfer",
        "layers1_4",
        "kat",
        "diffusion",
        "graph",
        "bayes",
        "retrieval_dt",
    ):
        h = d[["pregnancy", m]].dropna()
        yy = h.pregnancy.to_numpy(int)
        pp = h[m].to_numpy(float)
        a, b = np.where(yy == 1)[0], np.where(yy == 0)[0]
        bs = [
            auc(yy[i], pp[i])
            for i in (np.r_[rng.choice(a, len(a)), rng.choice(b, len(b))] for _ in range(B))
        ]
        put(f"S8.{m}.auc", interval(bs, auc(yy, pp)))
        put(f"S8.{m}.brier", np.mean((yy - pp) ** 2))
        put(f"S8.{m}.means", 100 * pp.mean(), 100 * yy.mean(), 100 * (pp.mean() - yy.mean()))
    t = d["view"].eq("transfer")
    for name, k in (
        ("transfer_view", t),
        ("no_zero", t & ~d.blastocysts.eq(0)),
        (
            "day56",
            t
            & d.output_kind.eq("per_transfer")
            & d.transfer_day.isin([5, 6])
            & d.input_blastocysts.gt(0)
            & d.blastocysts.gt(0),
        ),
    ):
        g = d[k]
        put(f"D.{name}.n", len(g))
        put(f"D.{name}.events", g.pregnancy.sum())
        triple(f"D.{name}", compare(g.pregnancy, {"dt": g.dt})["dt"])
    put(
        "D.provenance",
        [
            d.amh_imputed.sum(),
            (d.afc_source != "afc").sum(),
            d.bmi_imputed.sum(),
            d.sperm_inferred.sum(),
        ],
    )
    for k, q in (
        ("zygotes", "zygotes"),
        ("blastocysts", "blastocysts"),
        ("good", "good_blastocysts"),
    ):
        o, f = d[q].to_numpy(float), d[f"med_{k}"].to_numpy(float)
        lo, hi = d[f"lo_{k}"], d[f"hi_{k}"]
        bs = [
            stats.spearmanr(f[i], o[i])[0]
            for i in (rng.integers(0, len(o), len(o)) for _ in range(B))
        ]
        put(f"STAGE.{k}.rho", interval(bs, stats.spearmanr(f, o)[0]))
        put(f"STAGE.{k}.coverage", 100 * ((o >= lo) & (o <= hi)).mean())
        put(f"STAGE.{k}.median_error", np.median(abs(o - f)))
        put(f"STAGE.{k}.totals", f.sum(), o.sum(), 100 * o.sum() / f.sum())
    put("STAGE.zygotes.rho_mii", stats.spearmanr(d.mii, d.zygotes)[0])
    g = e[e.result.isin(["euploid", "aneuploid"])]
    yy = g.result.eq("euploid").to_numpy(int)
    pp = g.dt_euploid.to_numpy(float)
    r = compare(yy, {"p": pp}, g.cycle.to_numpy())["p"]
    put("EUPLOID.n", len(g), g.cycle.nunique(), yy.sum(), len(g) - yy.sum(), len(e) - len(g))
    put("EUPLOID.auc", r["auc"])
    put("EUPLOID.brier", r["brier"][0])
    put("EUPLOID.rates", 100 * pp.mean(), 100 * yy.mean())
    ag = pd.cut(g.age, [0, 30, 34, 37, 41, 99], right=False)
    put(
        "EUPLOID.age_error",
        100
        * (
            pd.Series(pp).groupby(ag.to_numpy()).mean()
            - pd.Series(yy).groupby(ag.to_numpy()).mean()
        )
        .abs()
        .mean(),
    )
    process_control(s)


def process_control(s):
    """Rates, dispersion and replay of the Bernoulli CUSUM (one block per cycle) with the published thresholds."""
    limits = {
        "FR": (1.6964599609375002, 9.77734375),
        "BlR": (2.03955078125, 10.0109375),
        "MIIR": (2.0505004882812496, 9.31015625),
    }
    total = 0
    alerts = 0
    window = 0
    for m, (hw, ha) in limits.items():
        d = s[[f"{m}_x", f"{m}_n", "reference_window"]].dropna()
        x, n, w = (
            d[f"{m}_x"].to_numpy(float),
            d[f"{m}_n"].to_numpy(float),
            d.reference_window.to_numpy(bool),
        )
        p = x[w].sum() / n[w].sum()
        put(f"SPC.{m}.rate", x[w].sum(), n[w].sum(), wilson(x[w].sum(), n[w].sum()))
        put(f"SPC.{m}.change", 100 * (p - x[~w].sum() / n[~w].sum()))
        phi = (((x[w] - n[w] * p) ** 2) / (n[w] * p * (1 - p))).sum() / (w.sum() - 1)
        rho = (phi - 1) / (n[w].mean() - 1)
        put(f"SPC.{m}.dispersion", phi)
        put(f"SPC.{m}.rho", rho)
        c = 0.0
        above = False
        k = 0
        z = p
        var = 0.0
        out = 0
        for xi, ni, wi in zip(x, n, w):
            c = max(0.0, c + xi * np.log(0.5) - ni * np.log(1 - p + 0.5 * p))
            if c > ha:
                alerts += 1
                c = 0.0
                above = False
            elif c > hw and not above:
                above = True
                k += 1
                window += wi
            elif c == 0:
                above = False
            v = p * (1 - p) / ni * (1 + (ni - 1) * rho)
            z = 0.2 * xi / ni + 0.8 * z
            var = 0.04 * v + 0.64 * var
            out += abs(z - p) > 3 * np.sqrt(var)
        put(f"SPC.{m}.watch", k)
        put(f"SPC.{m}.ewma_outside", out)
        total += k
    put("SPC.watch", total)
    put("SPC.alert", alerts)
    put("SPC.watch_in_window", window)
    put("SPC.cycles", len(s), s.reference_window.sum())
    put("CRITIC.detection", 47, 48, 100 * np.array(wilson(47, 48)))


# ------------------------------------------------------------------ center E (release 7.1)
MAIN = ["dt", "layer7", "tabpfn", "kpi_network", "laya"]
LOCAL = ["dt", "lr", "hgb", "tabpfn_local"]


def recal_fit(d, m):
    return LogisticRegression(C=1e6, max_iter=1000).fit(
        clip_logit(d[m]).reshape(-1, 1), d.pregnancy.to_numpy(int)
    )


def recal(train, d, ms):
    return d.assign(
        **{m: recal_fit(train, m).predict_proba(clip_logit(d[m]).reshape(-1, 1))[:, 1] for m in ms}
    )


def count(k, d):
    put(k, len(d), d.pregnancy.sum(), d.patient.nunique())


def retrieval_predict(train, y, test, m):
    if m == "hgb":
        return (
            HistGradientBoostingClassifier(
                random_state=42,
                max_iter=100,
                learning_rate=0.08,
                max_leaf_nodes=12,
                l2_regularization=1,
            )
            .fit(train, y)
            .predict_proba(test)[:, 1]
        )
    X = train.loc[:, train.notna().any() & (train.nunique(dropna=True) > 1)]
    lo, hi = X.quantile(0.01), X.quantile(0.99)
    med = X.clip(lo, hi, axis=1).median()
    miss = [c for c in X if X[c].isna().any()]
    f = lambda Z: pd.concat(
        [
            Z[X.columns].clip(lo, hi, axis=1).fillna(med),
            Z[miss].isna().astype(float).add_prefix("miss_"),
        ],
        axis=1,
    )
    T = f(X)
    mu, sd = T.mean(), T.std(ddof=0).replace(0, 1.0)
    return (
        LogisticRegression(C=0.1, max_iter=5000)
        .fit(((T - mu) / sd).to_numpy(float), y)
        .predict_proba(((f(test) - mu) / sd).to_numpy(float))[:, 1]
    )


def loyo(key, h, raw, adjusted, k):
    y = h.pregnancy
    put(
        key,
        len(h),
        y.sum(),
        k,
        raw.mean(),
        adjusted.mean(),
        y.mean(),
        y.sum() / raw.sum(),
        y.sum() / adjusted.sum(),
        np.mean((y - raw) ** 2),
        np.mean((y - adjusted) ** 2),
    )


def center_e(f, z):
    f = f.copy()
    f["common"] = f[MAIN].notna().all(axis=1)
    per = f.output_kind.eq("per_transfer")
    f["day56"] = (
        f["view"].eq("transfer")
        & per
        & f.transfer_day.isin([5, 6])
        & f.blastocysts.gt(0)
        & f.input_blastocysts.gt(0)
    )
    old, new = f[f.year < 2026], f[f.year == 2026]
    train, test = old[old.dt.notna()], new[new.dt.notna()]
    for per_, a in (("E1", old), ("E2", new)):
        b = a[a.dt.notna()]
        c = a[a.common]
        for k, g in (
            ("eligible", a),
            ("scored", b),
            ("transfer_view", b[b["view"] == "transfer"]),
            ("per_transfer", b[b.output_kind == "per_transfer"]),
            ("current", b[b.output_kind == "current_cycle"]),
            ("blast", b[b.blastocysts > 0]),
            ("day56", b[b.day56]),
            ("common", c),
            ("common_blast", c[c.blastocysts > 0]),
            ("common_day56", c[c.day56]),
        ):
            count(f"{per_}.{k}.n", g)
        cur = b.output_kind.eq("current_cycle")
        d3 = b.transfer_day.eq(3)
        put(
            f"{per_}.day_table",
            d3.sum(),
            (d3 & cur).sum(),
            (d3 & (b.blastocysts > 0)).sum(),
            (b.transfer_day.isin([5, 6]) & cur).sum(),
            cur.sum(),
        )
        for k, g in (
            ("common", c),
            ("common_blast", c[c.blastocysts > 0]),
            ("common_day56", c[c.day56]),
        ):
            r = compare(g.pregnancy, {m: g[m] for m in MAIN}, g.patient.to_numpy())
            for m in MAIN:
                triple(f"{per_}.{k}.{m}", r[m])
        for k, g in (
            ("no_donor", b[b.donor == False]),
            ("amh_bmi", b[(b.amh_imputed == False) & (b.bmi_imputed == False)]),
        ):
            count(f"{per_}.{k}.n", g)
            put(f"{per_}.{k}.auc", auc(g.pregnancy.to_numpy(int), g.dt))
        for lab, g in (
            ("eligible", a),
            ("common", c),
            ("common_blast", c[c.blastocysts > 0]),
            ("common_day56", c[c.day56]),
            ("no_donor", b[b.donor == False]),
        ):
            put(
                f"{per_}.prov.{lab}",
                [
                    g.amh_imputed.sum(),
                    g.afc_source.ne("afc").sum(),
                    g.bmi_imputed.sum(),
                    g.sperm_inferred.sum(),
                    g.attempt_imputed.sum(),
                ],
            )
        pos = a[a.pregnancy == 1]
        put(f"{per_}.delivery", pos.delivery_field.sum(), len(pos))
        put(f"{per_}.ectopic", pos.ectopic.sum(), len(pos))
    g = old[old.common]
    put("E1.ectopic_auc", auc(np.where(train.ectopic, 0, train.pregnancy), train.dt))
    put("E.both_periods", len(set(old.patient) & set(new.patient)))
    # original transfer-level intervals (Table 4, Table S11): one generator, rows in the order of the table
    rng = np.random.default_rng(20261020)
    c = f[f.common].sort_values("file_order")
    for sub, mask in (("all", c.pregnancy.notna()), ("blast", c.blastocysts > 0)):
        for lab, yrs in (
            ("2023", [2023]),
            ("2024", [2024]),
            ("2025", [2025]),
            ("pooled", [2023, 2024, 2025]),
            ("2026", [2026]),
        ):
            h = c[mask & c.year.isin(yrs)]
            y = h.pregnancy.to_numpy(int)
            ix = [rng.integers(0, len(h), len(h)) for _ in range(B)]
            put(f"S11.{sub}.{lab}.n", len(h), y.sum())
            v = {}
            for m in MAIN:
                p = h[m].to_numpy(float)
                v[m] = np.array(
                    [auc(y[i], p[i]) if 0 < y[i].sum() < len(i) else np.nan for i in ix]
                )
                put(f"S11.{sub}.{lab}.{m}", interval(v[m], auc(y, p)))
            for m in MAIN[1:]:
                put(
                    f"S11.{sub}.{lab}.{m}.delta",
                    interval(v[m] - v["dt"], auc(y, h[m]) - auc(y, h.dt)),
                )

    # calibration in the large and center intercept (Table S12): retrospective years with the intercept fitted
    # on the two other years, 2026 with the intercept fitted on all retrospective years
    def row(key, h, p):
        put(
            key,
            len(h),
            h.pregnancy.mean(),
            p.mean(),
            h.pregnancy.sum() / p.sum(),
            np.mean((h.pregnancy - p) ** 2),
            slope(h.pregnancy, p),
        )

    PER = (
        ("2023", [2023]),
        ("2024", [2024]),
        ("2025", [2025]),
        ("pooled", [2023, 2024, 2025]),
        ("2026", [2026]),
    )
    adj = {}
    for m, base, s, sel in (
        ("laya", f[f.common], "laya_intercept", None),
        ("laya", f[f.laya.notna()], "loyo_laya", None),
        ("dt", f[per & f.dt.notna()], "loyo_dt", None),
    ):
        u = pd.Series(np.nan, index=f.index)
        for yr in (2023, 2024, 2025, 2026):
            tr = base[(base.year < 2026) & (base.year != yr)]
            te = base[base.year == yr]
            k = shift(tr.pregnancy, tr[m])
            u[te.index] = expit(clip_logit(te[m]) + k)
            if s.startswith("loyo") and yr < 2026:
                loyo(f"CAL.{s}.{yr}", te, te[m], u[te.index], k)
        if s.startswith("loyo"):
            h = base[base.year < 2026]
            k = shift(h.pregnancy, h[m])
            loyo(f"CAL.{s}.all", h, h[m], expit(clip_logit(h[m]) + k), k)
        adj[s] = u
    for sub, mask in (("all", f.common), ("blast", f.common & (f.blastocysts > 0))):
        for lab, yrs in PER:
            h = f[mask & f.year.isin(yrs)]
            for m in MAIN:
                row(f"CAL.{sub}.{lab}.{m}", h, h[m])
            row(f"CAL.{sub}.{lab}.laya_intercept", h, adj["laya_intercept"][h.index])
    dy, ly = ([R[f"CAL.loyo_{m}.{y}"][7] for y in (2023, 2024, 2025)] for m in ("dt", "laya"))
    put("INT.dt.year_range", min(dy), max(dy))
    put("INT.laya.year_range", min(ly), max(ly))
    h = f[per & f.dt.notna() & (f.year == 2026)]
    u = adj["loyo_dt"][h.index]
    put("INT.dt.2026", h.pregnancy.sum() / u.sum())
    put("INT.dt.brier", np.mean((h.pregnancy - h.dt) ** 2), np.mean((h.pregnancy - u) ** 2))
    put("INT.laya.retro", R["CAL.blast.pooled.laya_intercept"][3])
    put("INT.laya.2026", R["CAL.blast.2026.laya_intercept"][3])
    put("INT.laya.2026_all", R["CAL.all.2026.laya_intercept"][3])
    # returning patients
    early = set(old.patient)
    frozen = set(z.loc[z.year < 2026, "patient"])
    ret = test.patient.isin(early)
    put("RET.returning", ret.sum(), test[ret].patient.nunique())
    for k, g in (
        ("all", test),
        ("no_fresh", test[~ret]),
        ("day56", test[test.day56]),
        ("day56_no_fresh", test[test.day56 & ~ret]),
        ("no_any", test[~test.patient.isin(early | frozen)]),
        ("day56_no_any", test[test.day56 & ~test.patient.isin(early | frozen)]),
    ):
        count(f"RET.{k}.n", g)
        triple(f"RET.{k}", compare(g.pregnancy, {"dt": g.dt}, g.patient.to_numpy())["dt"])
    q = z[(z.year == 2026) & ~z.patient.isin(early | frozen)]
    count("RET.frozen.n", q)
    r = compare(q.pregnancy, {"a": q.lr_m0, "b": q.lr_m0_transfer}, q.patient.to_numpy())
    triple("RET.frozen_m0", r["a"])
    triple("RET.frozen_m0_transfer", r["b"])
    # simple models at the retrieval stage, fitted here on 2023-2025
    a = f[f.retrieval_dt.notna()].copy()
    X = a[["age", "amh", "afc", "bmi", "attempt", "follicles", "oocytes", "mii"]].astype(float)
    for s in ("ejaculate", "donor", "testicular_OA", "testicular_NOA", "epididymal"):
        X["source_" + s] = a.sperm_source.eq(s).astype(float)
    tr, te = a.year < 2026, a.year == 2026
    yy = a.pregnancy[tr].to_numpy(int)
    T, V = a[tr].copy(), a[te].copy()
    T["dt"], V["dt"] = T.retrieval_dt, V.retrieval_dt
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X[tr], yy, T.patient))
    for m in ("lr", "hgb"):
        oof = np.full(len(T), np.nan)
        for i, j in folds:
            oof[j] = retrieval_predict(X[tr].iloc[i], yy[i], X[tr].iloc[j], m)
        T[m] = oof
        V[m] = retrieval_predict(X[tr], yy, X[te], m)
    C = recal(T, V, ["dt", "lr", "hgb"])
    for k, w in (
        ("all", V.dt.notna()),
        ("no_return", ~V.patient.isin(early)),
        ("no_donor", V.donor == False),
    ):
        count(f"RS.{k}.n", V[w])
        r = compare(
            V[w].pregnancy, {m: V[w][m] for m in ("dt", "lr", "hgb")}, V[w].patient.to_numpy(), "dt"
        )
        q = compare(
            C[w].pregnancy, {m: C[w][m] for m in ("dt", "lr", "hgb")}, C[w].patient.to_numpy(), "dt"
        )
        for m in r:
            put(f"RS.{k}.{m}.auc", r[m]["auc"])
            put(f"RS.{k}.{m}.brier", q[m]["brier"])
        for m in ("lr", "hgb"):
            put(f"RS.{k}.{m}.dauc", r[m]["dauc"])
            put(f"RS.{k}.{m}.dbrier", q[m]["dbrier"])
    # simple models on the recorded transfer data (stored predictions of the locally fitted models)
    C = recal(train, test, LOCAL)
    for k, w in (("all", test.dt.notna()), ("blast", test.blastocysts > 0), ("day56", test.day56)):
        count(f"TS.{k}.n", test[w])
        sets = [("raw", test), ("cal", C)]
        if k != "all":
            sub = train[train.blastocysts > 0] if k == "blast" else train[train.day56]
            sets.append(("sub", recal(sub, test, LOCAL)))
        for lab, h in sets:
            r = compare(h[w].pregnancy, {m: h[w][m] for m in LOCAL}, h[w].patient.to_numpy(), "dt")
            for m in LOCAL:
                put(f"TS.{k}.{lab}.{m}.auc", r[m]["auc"])
                put(f"TS.{k}.{lab}.{m}.brier", r[m]["brier"])
            for m in LOCAL[1:]:
                put(f"TS.{k}.{lab}.{m}.dauc", r[m]["dauc"])
                put(f"TS.{k}.{lab}.{m}.dbrier", r[m]["dbrier"])
    fusion(train, test)
    substitution(f, test)
    stages(f)


def fusion(train, test):
    """Layer 7 rebuilt from the stored source estimates and normalized precisions; base precisions varied."""
    d = pd.concat([train, test]).dropna(
        subset=["prior_pull", "source_simulation", "source_kat", "source_graph"]
    )
    L = np.c_[clip_logit(d.source_simulation), clip_logit(d.source_kat), clip_logit(d.source_graph)]
    pp, wk, wg = d.prior_pull.to_numpy(), d.weight_kat.to_numpy(), d.weight_graph.to_numpy()

    def fuse(a=1.0, k=2.4, g=1.0):
        w = np.c_[pp * a, (1 - pp) * wk * k / 2.4, (1 - pp) * wg * g]
        return expit((w * L).sum(1) / w.sum(1))

    put("FUSE.max_error", np.nanmax(abs(fuse() - d.layer7)))
    y = d.pregnancy.to_numpy(int)
    yr = d.year.to_numpy()
    st = np.full(len(d), np.nan)
    lr = lambda m: LogisticRegression(C=1e6, max_iter=1000).fit(L[m], y[m])
    for q in (2023, 2024, 2025):
        st[yr == q] = lr((yr < 2026) & (yr != q)).predict_proba(L[yr == q])[:, 1]
    st[yr == 2026] = lr(yr < 2026).predict_proba(L[yr == 2026])[:, 1]
    V = {
        "published": fuse(),
        "equal": fuse(1, 1, 1),
        "simulation": d.source_simulation.to_numpy(),
        "kat": d.source_kat.to_numpy(),
        "graph": d.source_graph.to_numpy(),
        "evidence": fuse(1e-9),
        "mean_logit": expit(L.mean(1)),
        "stacking": st,
    }
    grid = [
        fuse(a, k, g)
        for a, k, g in itertools.product((0.5, 1, 2), (0.5, 1, 1.5, 2.4, 4, 10), (0.5, 1, 2))
    ]
    for lab, m in (
        ("E2_blast", (yr == 2026) & (d.input_blastocysts > 0)),
        ("E2", yr == 2026),
        ("E1", yr < 2026),
    ):
        m = np.asarray(m)
        r = compare(y[m], {k: v[m] for k, v in V.items()}, d.patient.to_numpy()[m], "published")
        for k in V:
            put(f"FUSE.{lab}.{k}", r[k]["auc"][0])
            put(f"FUSE.{lab}.{k}.brier", r[k]["brier"][0])
            put(f"FUSE.{lab}.{k}.oe", r[k]["oe"][0])
            if k != "published":
                put(f"FUSE.{lab}.{k}.dauc", r[k]["dauc"])
        s = np.array(
            [[auc(y[m], v[m]), np.mean((y[m] - v[m]) ** 2), y[m].sum() / v[m].sum()] for v in grid]
        )
        for j, k in enumerate(("auc", "brier", "oe")):
            put(f"FUSE.{lab}.grid.{k}", s[:, j].min(), s[:, j].max())


def substitution(f, test):
    """Local models fitted on recorded inputs; AMH and BMI of the 2026 transfers replaced by the DT defaults."""
    cols = [c for c in f if c.startswith("x_")]
    tr = f.year < 2026
    y = test.pregnancy.to_numpy(int)
    rng = np.random.default_rng(2026)
    g = test.patient.to_numpy()
    code, u = pd.factorize(pd.Series(g))
    order = np.argsort(code, kind="stable")
    cnt = np.bincount(code)
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    ix = []
    for _ in range(B):
        s = rng.integers(0, len(u), len(u))
        c = cnt[s]
        ix.append(
            order[np.repeat(start[s], c) + np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)]
        )
    S = {"recorded": test[cols]}
    S["defaults"] = test[cols].assign(x_b_amh=2.0, x_b_bmi=23.0)
    S["age35"] = S["defaults"].assign(x_b_age=35.0)
    same = (
        (test.amh_imputed == False) & (test.bmi_imputed == False) & (test.afc_source == "afc")
    ).to_numpy()
    for m, model in (
        (
            "lr",
            make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(max_iter=2000),
            ),
        ),
        (
            "gb",
            HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=200, random_state=42
            ),
        ),
    ):
        model.fit(f.loc[tr, cols], f.pregnancy[tr])
        P = {k: model.predict_proba(v)[:, 1] for k, v in S.items()}
        for k, p in P.items():
            put(f"SUB.{m}.{k}.auc", auc(y, p))
            put(f"SUB.{m}.{k}.brier", np.mean((y - p) ** 2))
            if k != "recorded":
                ch = 100 * abs(p - P["recorded"])
                put(
                    f"SUB.{m}.{k}.dauc",
                    interval(
                        [
                            auc(y[i], p[i]) - auc(y[i], P["recorded"][i])
                            for i in ix
                            if 0 < y[i].sum() < len(i)
                        ],
                        auc(y, p) - auc(y, P["recorded"]),
                    ),
                )
                put(f"SUB.{m}.{k}.change", np.median(ch), ch.max())
        ch = 100 * abs(P["defaults"] - P["recorded"])[same]
        put(f"SUB.{m}.same20", np.median(ch), ch.max())


def stages(f):
    """Stage totals by year and comparison with average development rates, center E."""
    rates = dict(zygotes=(0.7156, 0.1492), blastocysts=(0.5331, 0.3084))
    rng = np.random.default_rng(20261222)
    a = f[f.year < 2026]
    for k in ("zygotes", "blastocysts", "good"):
        o = f"obs_{k}"
        r = [
            100 * g[o].sum() / g[f"med_{k}"].sum()
            for _, g in f[[o, f"med_{k}", "year"]].dropna().groupby("year")
        ]
        put(f"STAGE_E.{k}.ratio_range", min(r), max(r))

    def bb(n, p, r):
        return rng.binomial(n, rng.beta(p * (1 / r - 1), (1 - p) * (1 / r - 1), size=n.shape))

    for k in ("zygotes", "blastocysts"):
        q = a[[f"obs_{k}", "mii_table", f"med_{k}", f"lo_{k}", f"hi_{k}"]].astype(float).dropna()
        q = q[q.mii_table > 0]
        o, med, lo, hi = q[f"obs_{k}"], q[f"med_{k}"], q[f"lo_{k}"], q[f"hi_{k}"]
        n = np.repeat(np.round(q.mii_table.to_numpy()).astype(int)[None], 4000, 0)
        s = bb(n, *rates["zygotes"])
        if k == "blastocysts":
            s = bb(s, *rates[k])
        b, bl, bh = np.percentile(s, [50, 2.5, 97.5], axis=0)
        put(f"STAGE_E.{k}.error", (o - med).abs().mean(), np.abs(o - b).mean())
        put(f"STAGE_E.{k}.width", (hi - lo).mean(), (bh - bl).mean())
        put(f"STAGE_E.{k}.coverage", 100 * ((o >= lo) & (o <= hi)).mean())


# ------------------------------------------------------------------ comparison with the article
def numbers(s):
    s = str(s).replace("−", "-").replace("\u2009", "")
    out = []
    for m in re.finditer(r"(?<![\d.])([+-]?)(\d+(?:,\d{3})*(?:\.\d+)?)", s):
        t = m.group(2).replace(",", "")
        out.append((float(m.group(1) + t), len(t.split(".")[1]) if "." in t else 0))
    return out


def report(values, folder):
    rows = []
    for r in values.itertuples():
        printed = numbers(r.printed)
        calc = R.get(r.id)
        if calc is None or len(calc) != len(printed):
            rows.append(
                [
                    r.id,
                    r.where,
                    r.printed,
                    "" if calc is None else " ".join("%.4f" % v for v in calc),
                    "NOT CALCULATED" if calc is None else "LENGTH",
                ]
            )
            continue
        gap = [abs(c - v) - 0.5 * 10.0**-d for c, (v, d) in zip(calc, printed)]
        worst = max(gap)
        ok = (
            "MATCH"
            if worst <= 1e-6
            else (
                "MATCH, resampling"
                if gap[0] <= 1e-6 and len(printed) > 2 and max(gap[1:]) <= float(r.tolerance)
                else "DIFFERENT"
            )
        )
        rows.append(
            [
                r.id,
                r.where,
                r.printed,
                " ".join(f"{c:.{max(d, 0) + 1}f}" for c, (v, d) in zip(calc, printed)),
                ok,
            ]
        )
    t = pd.DataFrame(rows, columns=["id", "where", "printed", "calculated", "result"])
    folder.mkdir(parents=True, exist_ok=True)
    t.to_csv(folder / "comparison.csv", index=False, encoding="utf-8-sig")
    return t


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--tables", type=Path, required=True, help="folder with the seven analysis tables"
    )
    ap.add_argument("--report", type=Path, default=Path("report"), help="output folder")
    ap.add_argument(
        "--example", action="store_true", help="random tables: calculate, do not compare"
    )
    a = ap.parse_args()

    def read(name):
        return pd.read_csv(a.tables / f"{name}.csv", low_memory=False)

    four_center(read("four_center"))
    laya_development(read("laya_development"))
    print("four-center cohort done", flush=True)
    center_d(read("center_d_transfers"), read("center_d_euploidy"), read("center_d_process"))
    print("center D done", flush=True)
    center_e(read("center_e_fresh"), read("center_e_frozen"))
    print("center E done", flush=True)
    a.report.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [(k, " ".join(repr(round(x, 7)) for x in v)) for k, v in R.items()],
        columns=["id", "calculated"],
    ).to_csv(a.report / "calculated_values.csv", index=False)
    if a.example:
        print(f"{len(R)} results written; random tables are not compared with the article")
        return 0
    article = pd.read_csv(
        Path(__file__).with_name("article_values.csv"), encoding="utf-8-sig", dtype=str
    )
    t = report(article, a.report)
    print(t.result.value_counts().to_string())
    bad = t[~t.result.str.startswith("MATCH")]
    if len(bad):
        print(bad.to_string(index=False))
    return int(len(bad) > 0)


if __name__ == "__main__":
    sys.exit(main())
