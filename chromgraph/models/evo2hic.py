"""Evo2HiC's pretrained DNA encoder, as a frozen per-window embedder.

Evo2HiC (Fang et al., bioRxiv 2025.11.18.689171) distils Evo 2 (7B) into a
compact convolutional DNA encoder, guided by Hi-C. Its DNA-only path is
`model.DNA_encoder.encoder` (a `DNAEncoder`), which is what the authors' own
`inference/inference_dna_embeds.py` reads out as "1D DNA embeddings". That is
the representation used here.

The `DNAEncoder` class below is copied from the official repository
(https://github.com/CHNFTQ/Evo2HiC, model/DNAencoder.py, commit 4d1afae,
Apache-2.0) so the module needs neither the repository nor its imagen/einops
dependencies. Only the encoder is copied. One line differs: `pools` is copied
before `pools[-1]` is set, because upstream mutates the module-level settings
list (harmless there, a trap when building more than one encoder). The weights
are loaded with strict=True, so any architectural drift would fail loudly.

Weights: Zenodo record 23554884 (concept DOI 10.5281/zenodo.17917911),
`evo2hic_checkpoints.tar.zst`, directory `pretrained_weights`.

Input conventions, matched to the authors' loaders:
  * one-hot over A, C, G, T; N is the zero vector (dataset/DNA_loader.py);
  * a mappability track multiplies the one-hot by 0.3 + 0.7 * map. We have no
    Umap track on disk, so map = 1 everywhere: the input is the plain one-hot.
    This is disclosed in the protocol as a deviation from the authors' setup;
  * the encoder was pretrained at 2 kb resolution (train/pretrain.py), so it
    emits one vector per 2 kb. Each 5 kb window takes the overlap-weighted mean
    of the 2 kb vectors it covers (weights 0.4/0.4/0.2 and so on).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

ENCODER_RESOLUTION = 2000

# --------------------------------------------------------------------------- #
# copied verbatim from CHNFTQ/Evo2HiC model/DNAencoder.py (Apache-2.0)
# --------------------------------------------------------------------------- #


class DNAResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dropout=0.1):
        super().__init__()

        self.linear_conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.BatchNorm1d(out_channels),
            nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.BatchNorm1d(out_channels),
        )

        self.conv = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        hidden = self.linear_conv(x)
        out = self.dropout(self.conv(hidden)) + hidden
        return out


class DNAResBlock_v2(nn.Module):
    def __init__(self, pool, in_channels, out_channels, kernel_size, stride=1, padding=0, dropout=0):
        super().__init__()

        self.linear_conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=17, stride=pool, padding=8),
            nn.BatchNorm1d(out_channels),
        )

        self.conv = nn.Sequential(
            nn.Conv1d(out_channels, out_channels * 2, 9, 1, padding=4, bias=False),
            nn.BatchNorm1d(out_channels * 2),
            nn.SiLU(inplace=False),
            nn.Conv1d(out_channels * 2, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm1d(out_channels),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        hidden = self.linear_conv(x)
        out = self.dropout(self.conv(hidden)) + hidden
        return out


settings_base = {
    'encoder_resolution': 2000,
    'pools': [1, 4, 4, 5, 5, 5, 1],
    'kernel_sizes': [9, 9, 9, 9, 9, 9, 9],
    'paddings': [4, 4, 4, 4, 4, 4, 4],
    'hidden_dims': [64, 96, 128, 128, 128, 128, 128],
}


class DNAEncoder(nn.Module):
    def __init__(self, resolution, init_dim=4, encoder_version='v1'):
        super(DNAEncoder, self).__init__()

        self.resolution = resolution

        encoder_resolution = settings_base['encoder_resolution']
        pools = list(settings_base['pools'])          # copy: upstream mutates the module-level list
        kernel_sizes = settings_base['kernel_sizes']
        paddings = settings_base['paddings']
        hidden_dims = settings_base['hidden_dims']

        hidden_dims = [init_dim] + hidden_dims

        self.dim = hidden_dims[-1]

        assert resolution % encoder_resolution == 0
        pools[-1] = resolution // encoder_resolution

        blocks = []
        for p, hi, ho, k, pad in zip(pools, hidden_dims[:-1], hidden_dims[1:], kernel_sizes, paddings):
            if encoder_version == 'v1':
                blocks.append(nn.MaxPool1d(kernel_size=p))
                blocks.append(DNAResBlock(hi, ho, kernel_size=k, padding=pad))
            elif encoder_version == 'v2':
                blocks.append(DNAResBlock_v2(p, hi, ho, kernel_size=k, padding=pad))

        self.encoder = nn.Sequential(*blocks)

        self.output_dim = hidden_dims[-1]

    def forward(self, x, map):
        x = x * (0.3 + map.unsqueeze(-1) * 0.7)
        x = x.transpose(-1, -2).contiguous()
        out = self.encoder(x)
        return out

# --------------------------------------------------------------------------- #
# end of copied code
# --------------------------------------------------------------------------- #


ENCODER_PREFIX = "DNA_encoder.encoder."


def find_pretrained_checkpoint(root: Path) -> Path:
    """The pretrained-encoder checkpoint inside the extracted Zenodo archive."""
    hits = sorted(p for p in root.rglob("*.pt*") if "pretrained" in str(p.relative_to(root)))
    hits = [p for p in hits if (p.parent / "args.json").exists()]
    if len(hits) != 1:
        raise FileNotFoundError(
            f"expected exactly one pretrained Evo2HiC checkpoint (with args.json beside it) "
            f"under {root}, found {[str(h) for h in hits]}")
    return hits[0]


def load_encoder(ckpt: Path, device) -> tuple[DNAEncoder, dict]:
    """Build the encoder from the checkpoint's own args.json and load its weights strictly."""
    args = json.loads((ckpt.parent / "args.json").read_text())
    resolution = int(args.get("resolution", ENCODER_RESOLUTION))
    if resolution != ENCODER_RESOLUTION:
        raise ValueError(f"expected a 2 kb Evo2HiC encoder, checkpoint says {resolution}")
    enc = DNAEncoder(resolution, encoder_version=args.get("encoder_version", "v1"))
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    sub = {k[len(ENCODER_PREFIX):]: v for k, v in state.items() if k.startswith(ENCODER_PREFIX)}
    if not sub:
        raise KeyError(f"no '{ENCODER_PREFIX}*' keys in {ckpt}")
    enc.load_state_dict(sub, strict=True)
    return enc.to(device).eval(), args


def window_weights(n_windows: int, bin_size: int, res: int = ENCODER_RESOLUTION) -> np.ndarray:
    """(n_windows, n_positions) overlap weights from 2 kb encoder positions to bins."""
    total = n_windows * bin_size
    if total % res:
        raise ValueError(f"{n_windows} x {bin_size} bp is not a multiple of {res}")
    w = np.zeros((n_windows, total // res), np.float32)
    for i in range(n_windows):
        a, b = i * bin_size, (i + 1) * bin_size
        for p in range(a // res, -(-b // res)):
            w[i, p] = (min(b, (p + 1) * res) - max(a, p * res)) / bin_size
    return w


class Evo2HiCEmbedder:
    """Per-window embeddings (B, N, 128) from DNA codes (B, N, bin_size)."""

    name = "evo2hic"

    def __init__(self, ckpt: Path, device, bin_size: int, n_windows: int):
        self.encoder, self.args = load_encoder(ckpt, device)
        self.device = device
        self.dim = self.encoder.output_dim
        self.weights = torch.from_numpy(window_weights(n_windows, bin_size)).to(device)
        self.checkpoint = str(ckpt)

    @torch.no_grad()
    def __call__(self, seq: torch.Tensor) -> torch.Tensor:
        b, n, length = seq.shape
        codes = seq.reshape(b, n * length).to(self.device).long()
        onehot = torch.nn.functional.one_hot(codes.clamp(max=4), 5)[..., :4].float()  # N -> zeros
        mapp = torch.ones(codes.shape, device=self.device)                              # see module doc
        h = self.encoder(onehot, mapp)                                                  # (B, 128, P)
        return torch.einsum("np,bdp->bnd", self.weights, h)
