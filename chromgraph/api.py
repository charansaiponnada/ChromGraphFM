"""Use a trained ChromGraphFM as a sequence-only encoder.

    from chromgraph.api import load, embed
    model = load("results/full_seed1")             # a run directory or a checkpoint.pt
    z = embed(model, "ACGT...")                     # (n_windows, 256), one row per 5 kb

`embed` runs the Hi-C-free mode on DNA alone: only local edges (+/- local_radius
windows), each with the neutral strength 0.5, so no measured contact enters the
computation. With `contacts`, measured strengths for chosen window pairs are
added as distal edges, which is the with-Hi-C mode.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from chromgraph.config import Config, load_config
from chromgraph.data import BASE_CODE, N_CODE
from chromgraph.model import ChromGraphFM, build_model

NEUTRAL = 0.5


def load(path: str | Path, device: str | None = None) -> ChromGraphFM:
    """Load a trained model from a run directory or a checkpoint file."""
    path = Path(path)
    run_dir = path if path.is_dir() else path.parent
    ckpt = path / "checkpoint.pt" if path.is_dir() else path
    cfg = load_config(run_dir / "run_config.yaml")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def encode_dna(dna: str, bin_size: int) -> np.ndarray:
    """DNA text -> (n_windows, bin_size) uint8 codes; the last window is padded with N."""
    text = "".join(dna.split()).upper().encode("ascii")
    codes = BASE_CODE[np.frombuffer(text, dtype=np.uint8)]
    n = max(1, -(-codes.size // bin_size))
    out = np.full(n * bin_size, N_CODE, np.uint8)
    out[: codes.size] = codes
    return out.reshape(n, bin_size)


def _graph(n: int, cfg: Config, contacts: dict | None):
    ii, jj, ss, local = [], [], [], []
    for i in range(n):
        for d in range(1, cfg.data.local_radius + 1):
            if i + d < n:
                ii.append(i); jj.append(i + d); ss.append(NEUTRAL); local.append(True)
    for (i, j), s in (contacts or {}).items():
        i, j = min(i, j), max(i, j)
        if j - i >= cfg.data.min_separation and j < n:
            ii.append(i); jj.append(j); ss.append(float(s)); local.append(False)
    return (np.array([ii, jj], np.int64).reshape(2, -1), np.array(ss, np.float32),
            np.array(local, bool))


@torch.no_grad()
def embed(model: ChromGraphFM, dna: str | np.ndarray, contacts: dict | None = None,
          batch_windows: int | None = None) -> np.ndarray:
    """Per-window representations z (n_windows, d_model) for a DNA sequence.

    dna: text over A/C/G/T/N, or pre-encoded (n_windows, bin_size) codes.
    contacts: optional {(i, j): strength in (0, 1)} for window pairs; when given,
              the model runs with these distal edges (with-Hi-C mode).
    Long sequences are processed in chunks of `batch_windows` windows (default:
    the trained context, 128), so context does not extend across chunk borders.
    """
    cfg = model.cfg
    codes = encode_dna(dna, cfg.data.bin_size) if isinstance(dna, str) else np.asarray(dna)
    step = batch_windows or cfg.data.nodes_per_sample
    device = next(model.parameters()).device
    out = []
    for start in range(0, len(codes), step):
        chunk = codes[start:start + step]
        n = len(chunk)
        local_contacts = {(i - start, j - start): s for (i, j), s in (contacts or {}).items()
                          if start <= min(i, j) and max(i, j) < start + n}
        ei, es, loc = _graph(n, cfg, local_contacts)
        sep = np.abs(ei[1] - ei[0])
        batch = {
            "seq": torch.as_tensor(chunk[None], device=device),
            "edge_index": torch.as_tensor(ei[None], device=device),
            "edge_strength": torch.as_tensor(es[None], device=device),
            "edge_sep": torch.as_tensor(sep[None], device=device),
            "edge_mask": torch.ones(1, ei.shape[1], dtype=torch.bool, device=device),
            "edge_is_local": torch.as_tensor(loc[None], device=device),
            "node_hic_feat": torch.zeros(1, n, 3, device=device),
            "late_fusion": False,
        }
        z = model(batch, mask_frac=0.0, use_structure=bool(local_contacts)).z[0]
        out.append(z.float().cpu().numpy())
    return np.concatenate(out)
