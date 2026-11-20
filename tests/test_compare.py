"""Tests for the external-model comparison (chromgraph/compare.py).

Real shards and real weights only. A test whose inputs are not on disk is
skipped, never run on synthetic stand-ins. The suite checks that the comparison
is fair and wired correctly; it computes no validation number that the
protocol decides on.

    .venv/bin/python -m pytest tests/test_compare.py -v
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chromgraph import compare                                    # noqa: E402
from chromgraph.config import data_dir                            # noqa: E402
from chromgraph.models import (CADUCEUS_PYTHON, EVO2HIC_DIR,      # noqa: E402
                               build_embedder, neutral_local)
from chromgraph.train import collate                              # noqa: E402

HAVE_SHARDS = (data_dir() / "processed" / "GM12878" / "chr10_5000" / "qc.json").exists()
needs_shards = pytest.mark.skipif(not HAVE_SHARDS, reason="GM12878 shards not built")


@pytest.fixture(scope="module")
def cfg():
    return compare.data_config()


@pytest.fixture(scope="module")
def val(cfg):
    if not HAVE_SHARDS:
        pytest.skip("GM12878 shards not built")
    return compare.eval_set(cfg, "val")


@pytest.fixture(scope="module")
def batch(val):
    return collate([val.dataset[int(k)] for k in val.order[:2]])


# --------------------------------------------------------------------------- #
# the same data for every model
# --------------------------------------------------------------------------- #


@needs_shards
def test_eval_sets_match_existing_probe(cfg, val):
    """Same windows as chromgraph.probe / window_probe.py: 406 val samples, all 3,143
    train samples embedded, and the contact probe's 1,500-sample train subset."""
    train = compare.eval_set(cfg, "train")
    assert len(val.order) == 406
    assert len(train.order) == 3143
    expect = np.sort(np.random.default_rng(1234).choice(3143, 1500, replace=False))
    np.testing.assert_array_equal(train.probe_windows, expect)


def test_test_split_is_sealed():
    with pytest.raises(PermissionError):
        compare.run(("distance",), split="test")
    r = subprocess.run([sys.executable, "scripts/compare_models.py", "run", "--split", "test"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "sealed" in r.stderr


@needs_shards
def test_pairs_are_the_held_out_targets(val, tmp_path, monkeypatch):
    """The harness scores exactly the targets build_sample withholds, tagged by window."""
    monkeypatch.setattr(compare, "CACHE", tmp_path)
    sub = compare.EvalSet("val", val.cfg, val.dataset, val.order[:3], val.keys)
    compare.embed(sub, ["distance"], torch.device("cpu"), batch_size=2, num_workers=0,
                  log=lambda *_: None)
    pairs = compare.load_pairs(sub)
    expect_i, expect_y, expect_w = [], [], []
    for k in sub.order:
        s = val.dataset[int(k)]
        expect_i.append(s.tgt_index[0])
        expect_y.append(s.tgt_strength)
        expect_w.append(np.full(s.tgt_index.shape[1], k))
        assert not ({tuple(e) for e in s.tgt_index.T} & {tuple(e) for e in s.edge_index.T})
    np.testing.assert_array_equal(pairs["i"], np.concatenate(expect_i))
    np.testing.assert_array_equal(pairs["y"], np.concatenate(expect_y))
    np.testing.assert_array_equal(pairs["window"], np.concatenate(expect_w))


# --------------------------------------------------------------------------- #
# DNA only: no Hi-C reaches ChromGraphFM either
# --------------------------------------------------------------------------- #


@needs_shards
def test_neutral_local_strips_every_measured_strength(batch):
    from chromgraph.model import ChromGraphFM
    b = neutral_local(batch)
    local = b["edge_is_local"] & b["edge_mask"]
    assert torch.all(b["edge_strength"][local] == 0.5)
    assert not b["fusion_hic"]
    # and the Hi-C-free pass drops every distal edge
    model = ChromGraphFM(compare.data_config()).eval()
    n = b["seq"].shape[1]
    src, dst, strength, sep, dropped = model._edges(b, b["seq"].shape[0], n, use_structure=False)
    assert dropped.all()
    assert torch.all(strength == 0.5)
    assert int(sep.max()) <= compare.data_config().data.local_radius


def test_no_random_init_fallback():
    with pytest.raises(FileNotFoundError):
        build_embedder("no_such_run_seed9", torch.device("cpu"), 5000, 128)


# --------------------------------------------------------------------------- #
# external models: real weights, documented read-outs
# --------------------------------------------------------------------------- #


def test_evo2hic_window_weights():
    from chromgraph.models.evo2hic import window_weights
    w = window_weights(128, 5000)
    assert w.shape == (128, 320)
    np.testing.assert_allclose(w.sum(1), 1.0, atol=1e-6)
    np.testing.assert_allclose(w[0, :3], [0.4, 0.4, 0.2])
    np.testing.assert_allclose(w[1, 2:5], [0.2, 0.4, 0.4])


@needs_shards
def test_evo2hic_loads_strict_and_embeds(batch):
    try:
        emb = build_embedder("evo2hic", torch.device("cpu"), 5000, 128)
    except FileNotFoundError as exc:
        pytest.skip(f"Evo2HiC weights not extracted under {EVO2HIC_DIR}: {exc}")
    z = emb({"seq": batch["seq"][:1]})
    assert z.shape == (1, 128, 128)
    assert torch.isfinite(z).all()
    assert z.std() > 0


def test_caduceus_chunks_stay_within_trained_length():
    sys.path.insert(0, str(ROOT / "scripts"))
    from embed_caduceus import chunk_plan
    starts, width, owner = chunk_plan(128)
    assert width * 5000 <= 131_072
    assert starts[0] == 0 and starts[-1] + width == 128
    for w in range(128):                                    # every window inside its chunk
        assert starts[owner[w]] <= w < starts[owner[w]] + width
    # interior windows keep >= 6 windows (30 kb) of context on each side
    for w in range(13, 115):
        s = starts[owner[w]]
        assert w - s >= 6 and s + width - 1 - w >= 6


@pytest.mark.skipif(not CADUCEUS_PYTHON.exists(), reason="Caduceus venv not installed")
def test_caduceus_real_weights_rc_invariant():
    if not torch.cuda.is_available():
        pytest.skip("Caduceus kernels need CUDA")
    r = subprocess.run([str(CADUCEUS_PYTHON), "scripts/embed_caduceus.py", "--self-test"],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr


# --------------------------------------------------------------------------- #
# probe and decision
# --------------------------------------------------------------------------- #


@needs_shards
def test_probe_fits_on_real_embeddings_of_another_width(val, tmp_path, monkeypatch):
    """The shared probe runs at Evo2HiC's width (128) on real pairs and real embeddings."""
    from chromgraph.probe import fit_head, predict
    monkeypatch.setattr(compare, "CACHE", tmp_path)
    sub = compare.EvalSet("val", val.cfg, val.dataset, val.order[:3], val.keys)
    try:
        compare.embed(sub, ["evo2hic"], torch.device("cpu"), batch_size=1, num_workers=0,
                      log=lambda *_: None)
    except FileNotFoundError as exc:
        pytest.skip(f"Evo2HiC weights not extracted: {exc}")
    emb, pairs = compare.load_embeddings(sub, "evo2hic"), compare.load_pairs(sub)
    feats = compare._pair_features(emb, pairs)
    head = fit_head(val.cfg, feats, torch.device("cpu"), epochs=1, d_model=emb.shape[-1])
    pred = predict(head, feats, torch.device("cpu"))
    assert emb.shape[-1] == 128 and pred.shape == pairs["y"].shape and np.isfinite(pred).all()


def _copy_real(src: Path, out: Path, name: str):
    """A real prediction file, placed where compare.decide looks for `name`."""
    if not src.exists():
        pytest.skip(f"{src} not on disk")
    (out / name).mkdir(parents=True, exist_ok=True)
    (out / name / "probe_predictions_val.npz").write_bytes(src.read_bytes())


def test_decision_rule_on_real_predictions(tmp_path, monkeypatch):
    """The rule reads real files correctly in all three directions.

    Real validation predictions of ChromGraphFM Full: with Hi-C (head, long r ~0.5)
    versus DNA-only (neutral-local probe, long r ~0.2). With Hi-C must come out
    ahead, DNA-only behind, and a file compared with itself as no difference."""
    R = ROOT / "results"
    with_hic = {s: R / f"full_seed{s}" / "predictions_val_with_hic.npz" for s in (1, 2, 3)}
    dna_only = R / "neutral_local" / "full_seed1" / "probe_predictions_val.npz"
    models = ("full_seed1", "full_seed2", "full_seed3", "caduceus", "evo2hic")

    monkeypatch.setattr(compare, "OUT", tmp_path / "a")
    for s in (1, 2, 3):
        _copy_real(with_hic[s], tmp_path / "a", f"full_seed{s}")
    _copy_real(dna_only, tmp_path / "a", "caduceus")
    _copy_real(with_hic[1], tmp_path / "a", "evo2hic")
    c = compare.decide("val", models)["primary"]["comparisons"]
    assert c["full>caduceus"]["verdict"] == "chromgraphfm ahead"
    assert c["full>caduceus"]["ci_level"] == pytest.approx(0.975)

    monkeypatch.setattr(compare, "OUT", tmp_path / "b")
    for s in (1, 2, 3):
        _copy_real(dna_only, tmp_path / "b", f"full_seed{s}")
    _copy_real(with_hic[1], tmp_path / "b", "caduceus")
    _copy_real(dna_only, tmp_path / "b", "evo2hic")
    out = compare.decide("val", models)
    c = out["primary"]["comparisons"]
    assert c["full>caduceus"]["verdict"] == "chromgraphfm behind"
    assert c["full>evo2hic"]["verdict"] == "no detectable difference"
    assert c["full>evo2hic"]["diff"] == 0.0
    assert set(out["per_chromosome"]) == {"chr10", "chr11"}


def test_cli_help():
    r = subprocess.run([sys.executable, "scripts/compare_models.py", "--help"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0
    for word in ("bench", "embed", "run", "decide", "best", "caduceus", "evo2hic", "--open-test"):
        assert word in r.stdout
