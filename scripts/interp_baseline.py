"""Non-learned baseline for the with-Hi-C contact task (blind review, issue 7).

    python scripts/interp_baseline.py [--radius 2]

For each held-out target edge (i, j), predict its strength as the mean measured
strength of the CONDITIONING distal edges (k, l) with |k - i| <= r and
|l - j| <= r. These are exactly the edges a with-Hi-C model may attend over, so
the baseline measures how much of the with-Hi-C score is available by local
interpolation from neighbouring contacts. Long-range (>= 150 kb) Pearson r on
validation, the same targets as results/<run>/metrics.json. Writes
results/interp_baseline.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chromgraph.config import load_config, results_dir        # noqa: E402
from chromgraph.evaluate import pearson                       # noqa: E402
from chromgraph.train import ShardDataset                     # noqa: E402

LONG = 30                                                     # bins: 150 kb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--radius", type=int, default=2)
    args = ap.parse_args()
    cfg = load_config(results_dir() / "full_seed1" / "run_config.yaml")
    out = {}
    for split, chroms in (("val", cfg.data.chroms_val), ("test", cfg.data.chroms_test)):
        ds = ShardDataset(cfg, chroms, ["GM12878"], stride=cfg.data.nodes_per_sample)
        pred, true, covered = [], [], 0
        for k in range(len(ds)):
            s = ds[k]
            dist = ~s.edge_is_local
            ei, ej, es = s.edge_index[0][dist], s.edge_index[1][dist], s.edge_strength[dist]
            for a, b, y in zip(s.tgt_index[0], s.tgt_index[1], s.tgt_strength):
                if b - a < LONG:
                    continue
                near = (np.abs(ei - a) <= args.radius) & (np.abs(ej - b) <= args.radius)
                near |= (np.abs(ej - a) <= args.radius) & (np.abs(ei - b) <= args.radius)
                if near.any():
                    covered += 1
                    pred.append(es[near].mean())
                else:
                    pred.append(0.5)                          # no neighbour: neutral strength
                true.append(y)
        pred, true = np.array(pred), np.array(true)
        out[split] = {"radius": args.radius, "n_targets": int(len(true)),
                      "fraction_with_neighbour_edge": covered / max(1, len(true)),
                      "pearson_long": pearson(pred, true)}
        print(split, out[split], flush=True)
    (results_dir() / "interp_baseline.json").write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
