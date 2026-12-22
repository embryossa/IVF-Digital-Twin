#!/usr/bin/env python3
# Copyright 2025-2026 Sergei Sergeev
# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
# Commercial use requires a separate license: see COMMERCIAL-LICENSE.md
"""Writes random tables with the columns that reproduce_article.py reads.

    python make_example_tables.py --out example_tables

Every value is drawn from a simple distribution chosen by hand. No clinical record, fitted
distribution or summary of the study data is used. The tables show that the code runs and in which
format it expects data; the statistics calculated from them have no clinical meaning."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def counts(g, n):
    """Oocytes, MII oocytes, zygotes, blastocysts and good blastocysts, each limited by the previous."""
    oocytes = g.integers(2, 25, n)
    mii = np.maximum(1, g.binomial(oocytes, 0.8))
    zygotes = np.maximum(1, g.binomial(mii, 0.7))
    blastocysts = g.binomial(zygotes, 0.45)
    good = g.binomial(blastocysts, 0.6)
    return oocytes, mii, zygotes, blastocysts, good


def probability(g, y, strength=0.4):
    """Random probability with a weak relation to the outcome."""
    z = -0.6 + strength * (np.asarray(y) - 0.4) + g.normal(0, 0.7, len(y))
    return 1 / (1 + np.exp(-z))


def envelope(g, d, stage, observed):
    middle = np.maximum(0, np.asarray(observed) + g.integers(-2, 3, len(d)))
    d[f"med_{stage}"] = middle
    d[f"lo_{stage}"] = np.maximum(0, middle - 3)
    d[f"hi_{stage}"] = middle + 4


def four_center(g):
    n = 600
    d = pd.DataFrame({"record": np.arange(1, n + 1), "center": g.choice(list("ABCD"), n)})
    d["pregnancy"] = g.binomial(1, d.center.map({"A": 0.4, "B": 0.6, "C": 0.3, "D": 0.5}))
    for m in (
        "dt sim_cycle sim_transfer kat ft kan tabpfn diffusion laya laya_fields laya_unknown"
    ).split():
        d[m] = probability(g, d.pregnancy)
    d["graph"] = np.where(d.center.isin(["A", "D"]), probability(g, d.pregnancy), np.nan)
    d["match_graph"], d["match_context"] = g.random(n) < 0.05, g.random(n) < 0.05
    d["age"], d["attempt"], d["follicles"] = (
        g.integers(22, 45, n),
        g.integers(1, 5, n),
        g.integers(3, 30, n),
    )
    d["oocytes"], d["mii"], d["zygotes"], d["blastocysts"], d["good_blastocysts"] = counts(g, n)
    d["amh"], d["afc"], d["bmi"] = 2.0, 12, 23.0
    wide = g.random(n) < 0.5
    d["tab_low"], d["tab_high"] = d.tabpfn - 0.1 * wide, d.tabpfn + 0.1 * wide
    return d


def laya_development(g):
    y = g.binomial(1, 0.35, 300)
    return pd.DataFrame(
        {"pregnancy": y, "laya": probability(g, y, 1.0), "kan": probability(g, y, 0.6)}
    )


def center_d(g):
    n = 80
    d = pd.DataFrame({"record": np.arange(1, n + 1), "pregnancy": g.binomial(1, 0.45, n)})
    fallback = g.random(n) < 0.05
    d["view"] = np.where(fallback, "retrieval_fallback", "transfer")
    d["output_kind"] = np.where(fallback, "current_cycle", "per_transfer")
    d["transfer_day"], d["age"] = g.integers(5, 7, n), g.integers(22, 43, n)
    _, d["mii"], d["zygotes"], d["blastocysts"], d["good_blastocysts"] = counts(g, n)
    d["input_blastocysts"] = d.blastocysts
    for m in ("dt layer7 sim_transfer layers1_4 kat diffusion graph bayes retrieval_dt").split():
        d[m] = probability(g, d.pregnancy)
    envelope(g, d, "zygotes", d.zygotes)
    envelope(g, d, "blastocysts", d.blastocysts)
    envelope(g, d, "good", d.good_blastocysts)
    d["amh_imputed"], d["bmi_imputed"] = g.random(n) < 0.5, g.random(n) < 0.2
    d["afc_source"] = g.choice(["afc", "follicles"], n)
    d["sperm_inferred"], d["attempt_imputed"] = g.random(n) < 0.1, False
    m = 90
    e = pd.DataFrame({"cycle": g.integers(1, 41, m), "age": g.integers(23, 43, m)})
    e.insert(1, "result", g.choice(["euploid", "aneuploid", "other"], m, p=[0.6, 0.35, 0.05]))
    e["dt_euploid"] = g.choice([0.2, 0.35, 0.5, 0.6, 0.7], m)
    k = 110
    s = pd.DataFrame({"order": np.arange(1, k + 1), "reference_window": np.arange(k) < 65})
    for name, rate in (("FR", 0.75), ("BlR", 0.5), ("MIIR", 0.8)):
        s[f"{name}_n"] = g.integers(2, 25, k)
        s[f"{name}_x"] = g.binomial(s[f"{name}_n"], rate)
    return d, e, s


def center_e(g):
    n = 1200
    d = pd.DataFrame({"record": np.arange(1, n + 1)})
    d["patient"] = [f"X{i:04d}" for i in g.integers(1, 1000, n)]
    d["year"] = g.choice([2023, 2024, 2025, 2026], n, p=[0.3, 0.3, 0.2, 0.2])
    d["pregnancy"] = g.binomial(1, 0.3, n)
    d["donor"] = g.random(n) < 0.15
    d["age"], d["amh"], d["afc"] = g.integers(22, 45, n), g.gamma(2, 1.5, n), g.integers(3, 30, n)
    d["bmi"], d["attempt"] = g.normal(24, 4, n), g.integers(1, 5, n)
    d["sperm_source"] = g.choice(["ejaculate", "donor", "testicular_OA"], n, p=[0.85, 0.1, 0.05])
    d["follicles"] = np.where(g.random(n) < 0.03, g.integers(3, 30, n), np.nan)
    d["oocytes"], d["mii"], zygotes, blastocysts, good = counts(g, n)
    d["blastocysts"] = d["input_blastocysts"] = blastocysts
    d["obs_zygotes"], d["obs_blastocysts"], d["obs_good"] = zygotes, blastocysts, good
    d["mii_table"] = d.mii
    envelope(g, d, "zygotes", zygotes)
    envelope(g, d, "blastocysts", blastocysts)
    envelope(g, d, "good", good)
    d["transfer_day"] = np.where(blastocysts > 0, g.integers(5, 7, n), 3)
    d["view"] = "transfer"
    d["output_kind"] = np.where(blastocysts > 0, "per_transfer", "current_cycle")
    recorded = {
        "age": d.age, "attempt": d.attempt, "follicles": g.integers(3, 30, n), "occ": d.oocytes,
        "inseminated": d.mii, "2pn": zygotes, "cleaved_d3": zygotes, "bl": blastocysts,
        "good_bl": good, "fert_rate": zygotes / d.mii, "cleav_rate": 1.0,
        "blast_rate": blastocysts / zygotes, "good_rate": good / np.maximum(blastocysts, 1),
        "occ_rate": g.uniform(0.5, 1, n), "frozen": np.maximum(0, blastocysts - 1),
        "transferred": g.integers(1, 3, n), "kpiscore": g.integers(5, 26, n), "amh": d.amh,
        "bmi": d.bmi,
    }  # fmt: skip
    for k, v in recorded.items():
        d[f"x_b_{k}"] = v
    for m in "source_simulation source_kat source_graph retrieval_dt".split():
        d[m] = probability(g, d.pregnancy)
    for m in "tabpfn kpi_network laya lr hgb tabpfn_local".split():
        d[m] = probability(g, d.pregnancy)
    d["prior_pull"] = g.uniform(0.15, 0.3, n)
    d["weight_kat"] = g.uniform(0.7, 0.8, n)
    d["weight_graph"] = 1 - d.weight_kat
    z = sum(
        w * np.log(d[s] / (1 - d[s]))
        for w, s in (
            (d.prior_pull, "source_simulation"),
            ((1 - d.prior_pull) * d.weight_kat, "source_kat"),
            ((1 - d.prior_pull) * d.weight_graph, "source_graph"),
        )
    )
    d["layer7"] = 1 / (1 + np.exp(-z))
    d["dt"] = np.where(blastocysts > 0, d.layer7, 0.0)
    for k in "amh_imputed bmi_imputed attempt_imputed sperm_inferred".split():
        d[k] = g.random(n) < 0.05
    d["afc_source"] = g.choice(["afc", "afc_from_occ"], n)
    d["ectopic"] = (d.pregnancy == 1) & (g.random(n) < 0.02)
    d["delivery_field"] = (d.pregnancy == 1) & (g.random(n) < 0.6)
    d["file_order"] = np.arange(n)
    k = 800
    z = pd.DataFrame({"record": np.arange(1, k + 1)})
    z["patient"] = [f"X{i:04d}" for i in g.integers(1, 2500, k)]
    z["year"], z["pregnancy"] = g.choice([2023, 2024, 2025, 2026], k), g.binomial(1, 0.45, k)
    z["lr_m0"], z["lr_m0_transfer"] = probability(g, z.pregnancy), probability(g, z.pregnancy)
    return d, z


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("example_tables"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    g = np.random.default_rng(1)
    d, e, s = center_d(g)
    fresh, frozen = center_e(g)
    tables = {
        "four_center": four_center(g),
        "laya_development": laya_development(g),
        "center_d_transfers": d,
        "center_d_euploidy": e,
        "center_d_process": s,
        "center_e_fresh": fresh,
        "center_e_frozen": frozen,
    }
    for name, t in tables.items():
        t.to_csv(a.out / f"{name}.csv", index=False)
        print(f"{name}.csv: {len(t)} random rows, {t.shape[1]} columns")


if __name__ == "__main__":
    main()
