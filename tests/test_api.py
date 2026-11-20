"""chromgraph.api: shapes, determinism, and the Hi-C-free receptive field.

    python tests/test_api.py

Uses an untrained model on random DNA, so it needs no data and no GPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chromgraph.api import embed, encode_dna        # noqa: E402
from chromgraph.config import load_config            # noqa: E402
from chromgraph.model import build_model             # noqa: E402

failures = 0


def check(name, ok):
    global failures
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    failures += not ok


def main() -> int:
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "base.yaml")
    cfg.data.nodes_per_sample = 32                    # small and fast on CPU
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    w = cfg.data.bin_size
    rng = np.random.default_rng(0)
    dna = "".join(rng.choice(list("ACGT"), size=32 * w - 100))

    codes = encode_dna(dna, w)
    check("encode_dna pads the last window with N", codes.shape == (32, w) and codes[-1, -1] == 4)
    check("encode_dna maps lower case", (encode_dna("acgt", 4) == encode_dna("ACGT", 4)).all())

    z = embed(model, dna)
    check("embed shape is (windows, d_model)", z.shape == (32, cfg.model.d_model))
    check("embed is finite", np.isfinite(z).all())
    check("embed is deterministic", np.allclose(z, embed(model, dna)))

    # Hi-C-free reach: radius 3 per block x 4 blocks = 12 windows.
    reach = cfg.data.local_radius * cfg.model.block_layers
    mutated = codes.copy()
    mutated[0] = rng.integers(0, 4, size=w)
    dz = np.linalg.norm(embed(model, mutated) - z, axis=1)
    check(f"a change in window 0 reaches window {reach}", dz[reach] > 0)
    check(f"and never window {reach + 1} or beyond", np.all(dz[reach + 1:] == 0))

    zc = embed(model, codes, contacts={(0, 20): 0.9})
    dzc = np.linalg.norm(embed(model, mutated, contacts={(0, 20): 0.9}) - zc, axis=1)
    check("a contact edge carries the change to window 20", dzc[20] > 0)

    print("\nall api checks passed" if not failures else f"\n{failures} api check(s) failed")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
