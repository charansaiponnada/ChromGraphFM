"""Sensitivity analyses for the contact comparisons (no model is run).

    python scripts/sensitivity.py

1. Block bootstrap: resample 5 Mb blocks of samples instead of single samples,
   because neighbouring 640 kb samples are correlated. Same comparisons as
   scripts/decide.py, on val, test, and the neutral-local (sequence-only) setting.
2. With-Hi-C comparisons with a paired CI: Full vs B3 and Full vs B1, own head,
   measured distal graph supplied at inference (privileged input).
3. Separation strata: Hi-C-free probe r per band, to test the receptive-field
   explanation (local reach about +-60 kb).

Writes results/sensitivity.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import decide                                   # noqa: E402
from chromgraph.config import results_dir       # noqa: E402

BLOCK_BINS = 1000                               # 5 Mb at 5 kb


class BlockBootstrap(decide.Bootstrap):
    def __init__(self, keys):
        self.keys = keys
        block = np.array([f"{k.split(':')[1]}:{int(k.split(':')[2]) // BLOCK_BINS}" for k in keys])
        ids, inv = np.unique(block, return_inverse=True)
        rng = np.random.default_rng(decide.BOOT_SEED)
        draws = rng.multinomial(len(ids), np.full(len(ids), 1.0 / len(ids)), size=decide.N_BOOT)
        self.counts = draws[:, inv].astype(np.float64)       # each window gets its block's count
        self.n_blocks = len(ids)


def block_decision(split, root):
    orig = decide.Bootstrap
    decide.Bootstrap = BlockBootstrap
    try:
        out = decide.decide_claims("v1", (1, 2, 3), split, root)
    finally:
        decide.Bootstrap = orig
    return [{k: c[k] for k in ("comparison", "diff", "ci95", "seeds_ahead", "pass")}
            for c in out["comparisons"]]


def with_hic(root):
    def load(run):
        z = np.load(root / run / "predictions_val_with_hic.npz")
        return {k: z[k] for k in z.files}
    runs = {a: [load(f"{r}_seed{s}") for s in (1, 2, 3)]
            for a, r in (("full", "full"), ("b3", "b3_shuffled_hic"), ("b1", "b1_random_graph"))}
    keys = decide.union_keys(*(d for ds in runs.values() for d in ds))
    st = {a: [decide.window_stats(d, keys) for d in ds] for a, ds in runs.items()}
    res = {}
    for name, B in (("sample", decide.Bootstrap), ("block5Mb", BlockBootstrap)):
        boot = B(keys)
        res[name] = [decide.compare(boot, st["full"], st[y], f"with Hi-C: Full > {y}")
                     for y in ("b3", "b1")]
    return res


def strata(root, sub=""):
    out = {}
    for arm in ("full", "b3_shuffled_hic", "b0_dna_only", "b1_random_graph"):
        vals = {}
        for s in (1, 2, 3):
            m = json.loads((root / sub / f"{arm}_seed{s}" / "probe_metrics.json").read_text())
            for band, v in m["settings"]["val/probe_hic_free"].items():
                if isinstance(v, dict):
                    vals.setdefault(band, []).append(v["pearson"])
        out[arm] = {b: float(np.mean(v)) for b, v in vals.items()}
    return out


def main() -> int:
    root = results_dir()
    rep = {"block_bins": BLOCK_BINS,
           "block_bootstrap": {"val": block_decision("val", root),
                               "test": block_decision("test", root),
                               "val_neutral_local": block_decision("val", root / "neutral_local")},
           "with_hic": with_hic(root),
           "probe_strata_val": strata(root),
           "probe_strata_val_neutral_local": strata(root, "neutral_local")}
    (root / "sensitivity.json").write_text(json.dumps(rep, indent=2, default=float))
    for k, v in rep["block_bootstrap"].items():
        for c in v:
            print(f"{k:18s} {c['comparison']:24s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] {c['seeds_ahead']} {'PASS' if c['pass'] else 'fail'}")
    for k, v in rep["with_hic"].items():
        for c in v:
            print(f"with_hic {k:8s} {c['comparison']:24s} {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] {c['seeds_ahead']}")
    print(json.dumps(rep["probe_strata_val"], indent=1))
    print(json.dumps(rep["probe_strata_val_neutral_local"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
