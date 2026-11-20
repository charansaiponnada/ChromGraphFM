"""Frozen embedders for the external-model comparison (chromgraph/compare.py).

Every contender is reduced to the same thing: a function from the DNA of one
sample (128 windows x 5 kb) to one vector per window, computed with frozen
weights and no Hi-C. The comparison then fits the identical contact probe on
top of each (chromgraph/probe.py), so what differs between rows is only the
representation. See docs/preregistration_external_contact.md.

    spec                      model                                   weights
    ------------------------  --------------------------------------  -----------------------------------
    full_seed1 (any run dir)  ChromGraphFM, Hi-C-free, neutral local   results/<run>/checkpoint.pt
    caduceus                  Caduceus-PS 131k, d=256, 16 layers       HF kuleshov-group/... (pinned rev)
    evo2hic                   Evo2HiC pretrained DNA encoder, d=128    Zenodo 10.5281/zenodo.17917911
    distance                  no representation (separation only)      none -- the floor

No embedder has a random-initialisation fallback: a missing checkpoint is an
error, never a silent stand-in.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from chromgraph.config import REPO_ROOT, data_dir, load_config, results_dir

NEUTRAL = 0.5
EXTERNAL = ("caduceus", "evo2hic", "distance")
EVO2HIC_DIR = REPO_ROOT / "data" / "external" / "evo2hic"
CADUCEUS_PYTHON = Path(os.environ.get("CADUCEUS_PYTHON",
                                      Path.home() / ".venvs" / "caduceus" / "bin" / "python"))


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def neutral_local(batch: dict) -> dict:
    """Every local-edge strength -> 0.5, so no measured contact reaches the model.

    The Hi-C-free pass already drops the distal graph, but the +/- local_radius
    edges carry the MEASURED strength (graph.py:_local_edges) into EdgeBias.
    External models see DNA only, so ChromGraphFM must too
    (same as scripts/eval_neutral_local.py)."""
    batch = dict(batch)
    batch["edge_strength"] = torch.where(batch["edge_is_local"],
                                         torch.full_like(batch["edge_strength"], NEUTRAL),
                                         batch["edge_strength"])
    batch["fusion_hic"] = False
    return batch


class ChromGraphFMEmbedder:
    """z from a trained run, in the sequence-only setting (Hi-C-free + neutral local)."""

    in_process = True

    def __init__(self, run: str, device):
        from chromgraph.model import build_model
        run_dir = results_dir() / run
        ckpt = run_dir / "checkpoint.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"{ckpt} missing; no random-init fallback")
        self.name = run
        self.cfg = load_config(run_dir / "run_config.yaml")
        self.model = build_model(self.cfg).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.dim = self.cfg.model.d_model
        self.meta = {"kind": "chromgraphfm", "run": run, "arm": self.cfg.train.arm,
                     "seed": self.cfg.seed, "step": state.get("step"),
                     "checkpoint_sha256": sha256(ckpt),
                     "n_parameters": self.model.n_parameters(),
                     "setting": "hic_free + neutral local strengths (DNA only)"}

    @torch.no_grad()
    def __call__(self, batch: dict) -> torch.Tensor:
        batch = neutral_local(batch)
        batch["late_fusion"] = self.cfg.train.arm == "b4_late_fusion"
        return self.model(batch, mask_frac=0.0, use_structure=False).z.float()


class Evo2HiCBatchEmbedder:
    in_process = True
    name = "evo2hic"

    def __init__(self, device, bin_size: int, n_windows: int):
        from chromgraph.models.evo2hic import Evo2HiCEmbedder, find_pretrained_checkpoint
        ckpt = find_pretrained_checkpoint(EVO2HIC_DIR)
        self.inner = Evo2HiCEmbedder(ckpt, device, bin_size, n_windows)
        self.dim = self.inner.dim
        self.meta = {"kind": "evo2hic", "checkpoint": str(ckpt.relative_to(REPO_ROOT)),
                     "checkpoint_sha256": sha256(ckpt),
                     "n_parameters": sum(p.numel() for p in self.inner.encoder.parameters()),
                     "encoder_version": self.inner.args.get("encoder_version", "v1"),
                     "setting": "DNA encoder, 2 kb -> 5 kb overlap mean, mappability = 1"}

    def __call__(self, batch: dict) -> torch.Tensor:
        return self.inner(batch["seq"])


class DistanceOnly:
    """The floor: a constant representation, so the probe can use separation only."""

    in_process = True
    name = "distance"
    dim = 1
    meta = {"kind": "distance", "n_parameters": 0, "setting": "separation only"}

    def __call__(self, batch: dict) -> torch.Tensor:
        b, n, _ = batch["seq"].shape
        return torch.zeros(b, n, 1, device=batch["seq"].device)


class CaduceusEmbedder:
    """Runs scripts/embed_caduceus.py in the Caduceus venv over a list of samples."""

    in_process = False
    name = "caduceus"
    dim = 256

    def __init__(self, device):
        if not CADUCEUS_PYTHON.exists():
            raise FileNotFoundError(
                f"{CADUCEUS_PYTHON} missing. Caduceus needs its own venv (mamba-ssm kernels); "
                "see docs/preregistration_external_contact.md, or set CADUCEUS_PYTHON.")
        self.device = torch.device(device)
        # n_parameters, revision and versions come from the .json the script writes
        self.meta = {"kind": "caduceus", "python": str(CADUCEUS_PYTHON),
                     "setting": "last hidden state, RC-invariant, 130 kb chunks, window mean"}

    def gpus(self) -> list[str]:
        """CADUCEUS_GPUS="0,1" shards the samples over GPUs; otherwise the run's device."""
        if os.environ.get("CADUCEUS_GPUS"):
            return os.environ["CADUCEUS_GPUS"].split(",")
        return [str(self.device.index if self.device.index is not None else 0)]

    def embed_samples(self, samples: list[tuple[str, str, int]], out: Path,
                      bin_size: int, n_windows: int) -> None:
        """Contiguous shards, one process each; each sample is embedded on its own,
        so sharding changes no number, only the wall time.

        Resumable: the shard plan and every shard's partial output live in
        <out>_shards/ until the final file is assembled. A rerun after a kill reuses
        the plan and each shard continues from its last flushed sample, whatever
        GPUs are available then (shard k runs on gpus[k % len(gpus)])."""
        if out.exists() and out.with_suffix(".json").exists():
            return                                      # finished before an interruption
        gpus = self.gpus()
        work = out.parent / f"{out.stem}_shards"
        work.mkdir(parents=True, exist_ok=True)
        plan_file = work / "plan.json"
        key = [f"{c}:{ch}:{s}" for c, ch, s in samples]
        if plan_file.exists() and json.loads(plan_file.read_text())["samples"] == key:
            shards = [np.array(s) for s in json.loads(plan_file.read_text())["shards"]]
        else:
            shards = [s for s in np.array_split(np.arange(len(samples)), len(gpus)) if s.size]
            plan_file.write_text(json.dumps({"samples": key, "shards": [s.tolist() for s in shards]}))
        procs = []
        for k, idx in enumerate(shards):
            spec = work / f"samples_{k}.npz"
            np.savez(spec, cell_line=np.array([samples[i][0] for i in idx]),
                     chrom=np.array([samples[i][1] for i in idx]),
                     start=np.array([samples[i][2] for i in idx], np.int64))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[k % len(gpus)])
            procs.append(subprocess.Popen(
                [str(CADUCEUS_PYTHON), str(REPO_ROOT / "scripts" / "embed_caduceus.py"),
                 "--samples", str(spec), "--data-root", str(data_dir()),
                 "--bin-size", str(bin_size), "--n-windows", str(n_windows),
                 "--out", str(work / f"part_{k}.npy")], env=env, stdout=sys.stdout))
        codes = [p.wait() for p in procs]
        if any(codes):
            raise RuntimeError(f"Caduceus embedding failed: exit codes {codes} (rerun resumes)")
        parts = [np.load(work / f"part_{k}.npy", mmap_mode="r") for k in range(len(shards))]
        metas = [json.loads((work / f"part_{k}.json").read_text()) for k in range(len(shards))]
        full = np.lib.format.open_memmap(out.with_suffix(".partial.npy"), mode="w+",
                                         dtype=np.float16, shape=(len(samples),) + parts[0].shape[1:])
        for idx, part in zip(shards, parts):
            full[idx[0]:idx[-1] + 1] = part
        full.flush()
        del full, parts
        out.with_suffix(".partial.npy").rename(out)
        meta = dict(metas[0], seconds=max(m["seconds"] for m in metas),
                    gpu_seconds=sum(m["seconds"] for m in metas), gpus=gpus)
        out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        shutil.rmtree(work)


def build_embedder(spec: str, device, bin_size: int, n_windows: int):
    if spec == "caduceus":
        return CaduceusEmbedder(device)
    if spec == "evo2hic":
        return Evo2HiCBatchEmbedder(device, bin_size, n_windows)
    if spec == "distance":
        return DistanceOnly()
    return ChromGraphFMEmbedder(spec, device)
