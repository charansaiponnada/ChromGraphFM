"""Frozen Caduceus-PS per-window embeddings. Runs in its OWN virtualenv.

Caduceus needs the `mamba_ssm` CUDA kernels, which have no build for the main
venv's torch 2.14 / CUDA 13. It therefore runs in ~/.venvs/caduceus (torch
2.5.1 + cu124, mamba-ssm 2.2.6.post3, causal-conv1d 1.5.4; see
docs/preregistration_external_contact.md). This file imports nothing from
`chromgraph`, so it runs in that venv unchanged. chromgraph/compare.py calls it
as a subprocess.

    ~/.venvs/caduceus/bin/python scripts/embed_caduceus.py \
        --samples samples.npz --data-root data --out emb.npy
    ~/.venvs/caduceus/bin/python scripts/embed_caduceus.py --self-test

Representation:
  * model: kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16, at a
    pinned revision;
  * context: every sample is the same 128 x 5 kb = 640 kb that every other model
    sees, and nothing outside it. It is cut into chunks of 26 windows (130 kb,
    within the 131,072 bp the model was trained on) at a stride of 13 windows,
    and each window takes its embedding from the chunk whose centre is nearest,
    so it has at least ~30 kb of context on each side except at the sample's
    edges (where ChromGraphFM's context is one-sided too);
  * tokens: A, C, G, T, N -> ids 7-11 (the model's character tokenizer), no
    special tokens;
  * per position: the last hidden state is 2 x 256 channels (forward and
    reverse-complement halves). The RC half is channel-flipped and averaged with
    the forward half, the RC-invariant reading the authors use for downstream
    tasks (CaduceusForSequenceClassification, conjoined), kept position-aligned;
  * per window: the mean over its 5,000 positions -> 256 dimensions.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

MODEL_ID = "kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16"
REVISION = "d89eeb853136ea64da7feb3d0c8e909771b17ae6"
TOKEN_OFFSET = 7            # tokenizer: [CLS]0 [SEP]1 [BOS]2 [MASK]3 [PAD]4 [RESERVED]5 [UNK]6, A7 C8 G9 T10 N11
CHUNK_WINDOWS = 26
STRIDE_WINDOWS = 13


def load_model(device):
    from transformers import AutoModel
    net = AutoModel.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
    return net.to(device).eval()


def chunk_plan(n: int, width: int = CHUNK_WINDOWS, stride: int = STRIDE_WINDOWS):
    """Chunk starts, and for each window the chunk whose centre is nearest."""
    width = min(width, n)
    starts = list(range(0, n - width + 1, stride))
    if starts[-1] != n - width:
        starts.append(n - width)
    centres = np.array(starts) + width / 2
    owner = np.array([int(np.argmin(np.abs(centres - (w + 0.5)))) for w in range(n)])
    return starts, width, owner


@torch.no_grad()
def invariant_states(net, ids: torch.Tensor, d_model: int) -> torch.Tensor:
    """(B, L) token ids -> (B, L, d_model), RC-invariant, position-aligned."""
    h = net(input_ids=ids).last_hidden_state.float()
    return 0.5 * (h[..., :d_model] + torch.flip(h[..., d_model:], dims=[-1]))


@torch.no_grad()
def embed_sample(net, codes: np.ndarray, bin_size: int, device, d_model: int,
                 max_chunks: int) -> np.ndarray:
    """codes (n_windows, bin_size) uint8 -> (n_windows, d_model) float32."""
    n = codes.shape[0]
    starts, width, owner = chunk_plan(n)
    ids = torch.from_numpy(codes.astype(np.int64) + TOKEN_OFFSET).to(device)
    out = np.zeros((n, d_model), np.float32)
    for c0 in range(0, len(starts), max_chunks):
        group = list(range(c0, min(c0 + max_chunks, len(starts))))
        batch = torch.stack([ids[starts[c]:starts[c] + width].reshape(-1) for c in group])
        h = invariant_states(net, batch, d_model)                      # (G, width*bin, d)
        h = h.view(len(group), width, bin_size, d_model).mean(2)       # per-window mean
        for g, c in enumerate(group):
            for w in np.flatnonzero(owner == c):
                out[w] = h[g, w - starts[c]].cpu().numpy()
    return out


def self_test(device) -> int:
    """Reverse-complement invariance: embed(x)[w] must equal embed(rc(x))[n-1-w]."""
    net = load_model(device)
    d = net.config.d_model
    rng = np.random.default_rng(0)
    n, bin_size = 8, 1000
    codes = rng.integers(0, 4, size=(n * bin_size,), dtype=np.uint8)
    rc = (3 - codes[::-1]).copy()                                       # A<->T, C<->G, reversed
    a = embed_sample(net, codes.reshape(n, bin_size), bin_size, device, d, 4)
    b = embed_sample(net, rc.reshape(n, bin_size), bin_size, device, d, 4)[::-1]
    rel = float(np.abs(a - b).max() / (np.abs(a).max() + 1e-12))
    print(f"self-test: RC-invariance max relative error {rel:.2e} (window dim {d})")
    return 0 if rel < 1e-2 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=Path, help="npz with cell_line, chrom, start arrays")
    ap.add_argument("--data-root", type=Path)
    ap.add_argument("--bin-size", type=int, default=5000)
    ap.add_argument("--n-windows", type=int, default=128)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--max-chunks", type=int, default=3, help="chunks per forward pass (memory)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda")
    if args.self_test:
        return self_test(device)

    s = np.load(args.samples, allow_pickle=False)
    cells, chroms, starts = s["cell_line"], s["chrom"], s["start"]
    if args.out.exists() and args.out.with_suffix(".json").exists():
        print(f"  caduceus: {args.out.name} already complete", flush=True)
        return 0
    net = load_model(device)
    d = net.config.d_model
    shape = (len(starts), args.n_windows, d)

    # Resumable: rows [0, done) of the partial file are final. `done` is written only
    # after a flush, so a kill at any moment loses at most the last few samples.
    partial = args.out.with_suffix(".partial.npy")
    progress = args.out.with_suffix(".progress.json")
    done, prior_s = 0, 0.0
    if partial.exists() and progress.exists():
        p = json.loads(progress.read_text())
        out = np.lib.format.open_memmap(partial, mode="r+")
        if out.shape == shape and out.dtype == np.float16:
            done, prior_s = int(p["done"]), float(p["seconds"])
            print(f"  caduceus: resuming {args.out.name} at {done}/{len(starts)}", flush=True)
    if done == 0:
        out = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16, shape=shape)

    seqs: dict = {}
    t0 = time.time()
    for k in range(done, len(starts)):
        key = (str(cells[k]), str(chroms[k]))
        if key not in seqs:
            seqs[key] = np.load(args.data_root / "processed" / key[0] / f"{key[1]}_{args.bin_size}"
                                / "seq.npy", mmap_mode="r")
        codes = np.asarray(seqs[key][int(starts[k]):int(starts[k]) + args.n_windows])
        out[k] = embed_sample(net, codes, args.bin_size, device, d, args.max_chunks)
        if (k + 1) % 10 == 0 or k == len(starts) - 1:
            out.flush()
            tmp = progress.with_suffix(".tmp")
            tmp.write_text(json.dumps({"done": k + 1, "seconds": prior_s + time.time() - t0}))
            tmp.replace(progress)
        if k % 50 == 0 or k == len(starts) - 1:
            el = time.time() - t0
            print(f"  caduceus {k + 1}/{len(starts)}  {el:.0f}s this session  "
                  f"({el / (k + 1 - done):.2f}s/sample)", flush=True)
    out.flush()
    del out
    partial.rename(args.out)
    import mamba_ssm
    meta = {"model": MODEL_ID, "revision": REVISION, "dim": d,
            "n_parameters": sum(p.numel() for p in net.parameters()),
            "chunk_windows": CHUNK_WINDOWS,
            "stride_windows": STRIDE_WINDOWS, "dtype": "float32", "torch": torch.__version__,
            "mamba_ssm": mamba_ssm.__version__, "seconds": round(prior_s + time.time() - t0, 1)}
    progress.unlink(missing_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
