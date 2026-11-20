"""Evaluation-only analyses requested by an internal blind review.

    python scripts/review_analyses.py

Uses saved probe predictions only (no model runs):
  1. chromosome-block bootstrap for the downstream probes (resample whole
     chromosomes x 10 Mb blocks instead of 640 kb samples)
  2. one global primary family: {insulation, compartment, boundary} x
     {full>B0, full>B1}, test, both settings, Bonferroni over 6 per setting
  3. K562 conservation: correlation of GM12878 and K562 labels per task, and
     full-vs-control on bins where the two cell lines disagree
Writes results/review_analyses.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chromgraph.config import results_dir                     # noqa: E402
from chromgraph.evaluate import average_precision, pearson    # noqa: E402

O = results_dir() / "window_probes"
REG = {"insulation", "compartment", "k562_insulation", "k562_compartment", "expression"}
ARMS = {"full": "full", "b0": "b0_dna_only", "b1": "b1_random_graph", "b3": "b3_shuffled_hic"}
N_BOOT, SEED = 2000, 20261008
BLOCK = 2000                                       # bins: 10 Mb


def metric(t, p, y):
    ok = np.isfinite(y) & np.isfinite(p)
    return pearson(p[ok], y[ok]) if t in REG else average_precision(p[ok], y[ok])


def load(arm, seed, suffix):
    d = np.load(O / f"{ARMS[arm]}_seed{seed}{suffix}.npz")
    keys = d["keys"][d["sample"]]
    block = np.array([f"{k.split(':')[0]}:{int(k.split(':')[1]) // BLOCK}" for k in keys])
    return {k: d[k] for k in d.files} | {"block": block}


def block_compare(x, y, t, families, ci):
    """Seed-averaged difference with a block bootstrap; x, y: lists of 3 runs."""
    ids, inv = np.unique(x[0]["block"], return_inverse=True)
    rng = np.random.default_rng(SEED)
    members = [np.flatnonzero(inv == b) for b in range(len(ids))]
    point = np.mean([metric(t, a[f"pred_{t}"], a[f"true_{t}"]) - metric(t, b[f"pred_{t}"], b[f"true_{t}"])
                     for a, b in zip(x, y)])
    diffs = []
    for _ in range(N_BOOT):
        sel = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        diffs.append(np.mean([metric(t, a[f"pred_{t}"][sel], a[f"true_{t}"][sel]) -
                              metric(t, b[f"pred_{t}"][sel], b[f"true_{t}"][sel]) for a, b in zip(x, y)]))
    lo, hi = np.quantile(diffs, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    ahead = sum(metric(t, a[f"pred_{t}"], a[f"true_{t}"]) > metric(t, b[f"pred_{t}"], b[f"true_{t}"])
                for a, b in zip(x, y))
    return {"diff": float(point), "ci": [float(lo), float(hi)], "seeds_ahead": f"{ahead}/3",
            "n_blocks": int(len(ids)), "pass": bool(lo > 0 and ahead >= 2)}


def main() -> int:
    out = {"block_bins": BLOCK, "n_boot": N_BOOT}
    # 1 + 2: global primary family on test, both settings
    ci = 1 - 0.05 / 6
    for setting, suf in (("hic_free", "_test"), ("sequence_only", "_neutral_test")):
        runs = {a: [load(a, s, suf) for s in (1, 2, 3)] for a in ("full", "b0", "b1")}
        res = {}
        for t in ("insulation", "compartment", "boundary"):
            for c in ("b0", "b1"):
                r = block_compare(runs["full"], runs[c], t, 6, ci)
                res[f"{t}:full>{c}"] = r
                print(f"{setting:14s} {t:12s} full>{c}  {r['diff']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] "
                      f"{r['seeds_ahead']} blocks={r['n_blocks']} {'PASS' if r['pass'] else 'fail'}", flush=True)
        out[f"primary_family_{setting}"] = {"ci": ci, "results": res,
                                            "all_pass": all(v["pass"] for v in res.values())}

    # 3: K562 conservation and differential bins (validation, Hi-C-free)
    cons = {}
    gm = {a: [np.load(O / f"{ARMS[a]}_seed{s}.npz") for s in (1, 2, 3)] for a in ("full", "b0", "b1")}
    k5 = {a: [np.load(O / f"{ARMS[a]}_seed{s}_k562.npz") for s in (1, 2, 3)] for a in ("full", "b0", "b1")}
    for g, k in (("insulation", "k562_insulation"), ("compartment", "k562_compartment")):
        yg, yk = gm["full"][0][f"true_{g}"], k5["full"][0][f"true_{k}"]
        assert len(yg) == len(yk)
        ok = np.isfinite(yg) & np.isfinite(yk)
        r = pearson(yg[ok], yk[ok])
        if g == "compartment":
            diff = ok & (np.sign(yg) != np.sign(yk))            # switched A/B
        else:
            zg = (yg - np.nanmean(yg)) / np.nanstd(yg)
            zk = (yk - np.nanmean(yk)) / np.nanstd(yk)
            diff = ok & (np.abs(zg - zk) > 1.0)                 # insulation differs by > 1 s.d.
        sc = {a: float(np.mean([metric(k, run[f"pred_{k}"][diff], run[f"true_{k}"][diff]) for run in k5[a]]))
              for a in k5}
        cons[k] = {"gm12878_k562_label_r": float(r), "n_differential_bins": int(diff.sum()),
                   "score_on_differential_bins": sc,
                   "full_minus_b0": sc["full"] - sc["b0"], "full_minus_b1": sc["full"] - sc["b1"]}
        print(k, json.dumps(cons[k]), flush=True)
    out["k562_conservation"] = cons
    (results_dir() / "review_analyses.json").write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
