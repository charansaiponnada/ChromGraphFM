"""External-model contact comparison: ChromGraphFM vs Caduceus vs Evo2HiC.

Protocol (fixed before any number): docs/preregistration_external_contact.md.

The comparison is fair by construction. Every model:

  * sees the same DNA and nothing else: the same 128 x 5 kb samples, and no
    Hi-C. ChromGraphFM runs Hi-C-free with neutral local strengths (the
    measured local strengths are Hi-C too);
  * is frozen, and is read out once as one vector per 5 kb window;
  * gets the identical probe: chromgraph/probe.py's ContactHead, the same
    budget, seed and log(O/E) target, fitted on the same 1,500 training
    samples (311,135 held-out pairs), on standardised features;
  * is scored on the same held-out validation pairs, with the same metrics
    (chromgraph/evaluate.py) and the same paired window bootstrap
    (scripts/decide.py).

So the only thing that differs between rows is the representation.

Stages, each cached so a rerun only does what is missing:

    embed   per-window embeddings  -> data/interim/compare/<split>/<model>.npy
    probe   fit + predict          -> results/external_compare/<model>/
    decide  paired bootstrap       -> results/external_compare/decision_<split>.json
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from chromgraph.config import REPO_ROOT, Config, data_dir, load_config, results_dir
from chromgraph.evaluate import contact_metrics, save_predictions, window_keys
from chromgraph.models import build_embedder
from chromgraph.probe import PROBE_SEED, fit_head, predict
from chromgraph.train import ShardDataset, collate, to_device

# --- fixed by docs/preregistration_external_contact.md ------------------------
MAX_TRAIN_SAMPLES = 1500                       # = chromgraph.probe.probe_run
CONFIRM_RUNS = ("full_seed1", "full_seed2", "full_seed3")
REFERENCE_RUNS = ("b0_dna_only_seed1", "b0_dna_only_seed2", "b0_dna_only_seed3")
CLAIM_MODELS = ("caduceus", "evo2hic")
CI_LEVEL = 1 - 0.05 / len(CLAIM_MODELS)         # Bonferroni over the two comparisons
DEFAULT_MODELS = CONFIRM_RUNS + REFERENCE_RUNS + ("caduceus", "evo2hic", "distance")
STANDARDIZE = True
# ------------------------------------------------------------------------------

CACHE = data_dir() / "interim" / "compare"
OUT = results_dir() / "external_compare"


@dataclass
class EvalSet:
    """The samples of one split that every model embeds, and their target pairs."""

    split: str
    cfg: Config
    dataset: ShardDataset
    order: np.ndarray                     # dataset indices embedded, in this order
    keys: np.ndarray                      # window_keys(dataset); `window` indexes it
    pairs: dict = field(default_factory=dict)
    probe_windows: np.ndarray | None = None   # train only: the contact probe's 1,500 samples

    @property
    def samples(self) -> list[tuple[str, str, int]]:
        return [self.dataset.index[k] for k in self.order]

    @property
    def digest(self) -> str:
        h = hashlib.sha1(self.order.astype(np.int64).tobytes())
        h.update("\n".join(self.keys.tolist()).encode())
        return h.hexdigest()[:16]

    @property
    def dir(self) -> Path:
        return CACHE / self.split


def data_config() -> Config:
    """Graph construction for every model: base config, arm `full`.

    Targets do not depend on the arm (graph.py splits them off before any control
    is applied), and the sequence-only pass keeps only local edges, which no arm
    changes, so one stream serves every model."""
    return load_config(REPO_ROOT / "configs" / "base.yaml")


def _check_open(split: str, open_test: bool) -> None:
    if split == "test" and not open_test:
        raise PermissionError("test is sealed: pass open_test=True (--open-test), only after "
                              "the val decision, once (docs/preregistration_external_contact.md)")


def eval_set(cfg: Config, split: str) -> EvalSet:
    """Every sample of a split (the windows of chromgraph.probe and window_probe.py).

    Embedding reads DNA only, so it is allowed on every split; scoring test is
    what the seal guards (probe / run / decide)."""
    chroms = {"train": cfg.data.chroms_train, "val": cfg.data.chroms_val,
              "test": cfg.data.chroms_test}[split]
    ds = ShardDataset(cfg, chroms, cfg.data.cell_lines, stride=cfg.data.nodes_per_sample)
    es = EvalSet(split, cfg, ds, np.arange(len(ds)), window_keys(ds))
    if split == "train" and len(ds) > MAX_TRAIN_SAMPLES:
        # The contact probe trains on the same 1,500 samples as chromgraph.probe.frozen_pairs.
        es.probe_windows = np.sort(np.random.default_rng(PROBE_SEED).choice(
            len(ds), size=MAX_TRAIN_SAMPLES, replace=False))
    return es


# --------------------------------------------------------------------------- #
# embed
# --------------------------------------------------------------------------- #


def _emb_path(es: EvalSet, name: str) -> Path:
    return es.dir / f"{name}.npy"


def _cached(es: EvalSet, name: str) -> bool:
    meta = es.dir / f"{name}.json"
    return (_emb_path(es, name).exists() and meta.exists()
            and json.loads(meta.read_text()).get("digest") == es.digest)


def _pairs_cached(es: EvalSet) -> bool:
    p = es.dir / "pairs.npz"
    return p.exists() and str(np.load(p)["digest"]) == es.digest


def load_embeddings(es: EvalSet, name: str) -> np.ndarray:
    if not _cached(es, name):
        raise FileNotFoundError(f"no embeddings for {name} on {es.split} (digest {es.digest})")
    return np.load(_emb_path(es, name), mmap_mode="r")


def split_embeddings(name: str, chroms, ds) -> np.ndarray:
    """Cached embeddings for scripts/window_probe.py: row k is sample ds.index[k]."""
    cfg = data_config()
    split = {tuple(cfg.data.chroms_train): "train", tuple(cfg.data.chroms_val): "val",
             tuple(cfg.data.chroms_test): "test"}[tuple(chroms)]
    es = eval_set(cfg, split)
    if list(es.dataset.index) != list(ds.index):
        raise ValueError(f"{split}: window_probe.py's samples differ from the embedding cache's")
    return load_embeddings(es, name)


def load_pairs(es: EvalSet) -> dict:
    if not es.pairs:
        z = np.load(es.dir / "pairs.npz")
        es.pairs = {k: z[k] for k in ("sample", "i", "j", "sep", "y", "window")}
    return es.pairs


def embed(es: EvalSet, specs: list[str], device, batch_size: int = 4,
          num_workers: int = 4, log=print) -> dict:
    """Embed every sample of `es` with every model in `specs` that is not cached.

    Resumable at every level: each model is cached as soon as its pass finishes
    (one pass per in-process model, so a kill loses at most one model's pass),
    and Caduceus resumes sample by sample (models.CaduceusEmbedder). The target
    pairs are recorded during the first pass. Returns seconds per model."""
    es.dir.mkdir(parents=True, exist_ok=True)
    n_win, bin_size = es.cfg.data.nodes_per_sample, es.cfg.data.bin_size
    timing: dict = {}

    for spec in specs:
        if _cached(es, spec):
            continue
        e = build_embedder(spec, device, bin_size, n_win)
        if getattr(e, "cfg", None) is not None and e.cfg.data != es.cfg.data:
            raise ValueError(f"{e.name} was trained with other data settings than "
                             "configs/base.yaml; its windows would not match")
        if e.in_process:
            timing[e.name] = _pass(es, e, device, batch_size, num_workers, log)
            continue
        meta_p = es.dir / f"{e.name}.json"
        if meta_p.exists() and json.loads(meta_p.read_text()).get("digest") not in (None, es.digest):
            _emb_path(es, e.name).unlink(missing_ok=True)       # stale: another sample list
            meta_p.unlink()
        log(f"  [{es.split}] {e.name}: {len(es.order)} samples in its own venv")
        t0 = time.time()
        e.embed_samples(es.samples, _emb_path(es, e.name), bin_size, n_win)
        sub = json.loads(meta_p.read_text())
        _write_meta(es, e.name, sub["dim"], e.meta | sub)
        timing[e.name] = sub["seconds"]                     # embedding loop, without model load
        log(f"  [{es.split}] {e.name}: {sub['seconds']:.0f}s embedding, "
            f"{time.time() - t0:.0f}s with start-up")
        del e
    if not _pairs_cached(es):
        _pass(es, None, device, batch_size, num_workers, log)
    return timing


def _pass(es: EvalSet, e, device, batch_size: int, num_workers: int, log) -> float:
    """One pass over the samples: embed with `e` (if given), record pairs (if missing)."""
    n_win = es.cfg.data.nodes_per_sample
    need_pairs = not _pairs_cached(es)
    loader = DataLoader(Subset(es.dataset, es.order.tolist()), batch_size=batch_size,
                        shuffle=False, collate_fn=collate, num_workers=num_workers)
    out = None if e is None else np.lib.format.open_memmap(
        es.dir / f"{e.name}.partial.npy", mode="w+", dtype=np.float16,
        shape=(len(es.order), n_win, e.dim))
    secs = 0.0
    cols = {k: [] for k in ("sample", "i", "j", "sep", "y")}
    row = 0
    t_start = time.time()
    label = e.name if e is not None else "pairs"
    for n_batch, batch in enumerate(loader):
        b = batch["seq"].shape[0]
        if need_pairs:
            m = batch["tgt_mask"]
            bi = torch.arange(b).view(b, 1).expand_as(m)
            i, j = batch["tgt_index"][:, 0], batch["tgt_index"][:, 1]
            cols["sample"].append((row + bi[m]).numpy())
            cols["i"].append(i[m].numpy())
            cols["j"].append(j[m].numpy())
            cols["sep"].append((j - i).abs()[m].numpy())
            cols["y"].append(batch["tgt_strength"][m].numpy())
        if e is not None:
            t0 = time.time()
            z = e(to_device(batch, device))
            out[row:row + b] = z.half().cpu().numpy()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            secs += time.time() - t0
        row += b
        if n_batch % 100 == 0:
            log(f"  [{es.split}] {label}: {row}/{len(es.order)} samples  "
                f"{time.time() - t_start:.0f}s")
    if e is not None:
        out.flush()
        del out
        (es.dir / f"{e.name}.partial.npy").rename(_emb_path(es, e.name))
        _write_meta(es, e.name, e.dim, e.meta | {"seconds": round(secs, 1)})
    if need_pairs:
        pairs = {k: np.concatenate(v) for k, v in cols.items()}
        pairs["window"] = es.order[pairs["sample"]]
        tmp = es.dir / f"pairs.{os.getpid()}.npz"             # atomic: lanes may race here
        np.savez(tmp, digest=es.digest, order=es.order, keys=es.keys, **pairs)
        os.replace(tmp, es.dir / "pairs.npz")
    return secs


def _write_meta(es: EvalSet, name: str, dim: int, meta: dict) -> None:
    (es.dir / f"{name}.json").write_text(json.dumps(
        {"digest": es.digest, "split": es.split, "n_samples": int(len(es.order)),
         "dim": int(dim), **meta}, indent=2))


# --------------------------------------------------------------------------- #
# probe
# --------------------------------------------------------------------------- #


def _pair_features(emb: np.ndarray, pairs: dict, mu=None, sd=None):
    zi = np.asarray(emb[pairs["sample"], pairs["i"]], np.float32)
    zj = np.asarray(emb[pairs["sample"], pairs["j"]], np.float32)
    if mu is not None:
        zi, zj = (zi - mu) / sd, (zj - mu) / sd
    return (torch.from_numpy(zi).half(), torch.from_numpy(zj).half(),
            torch.from_numpy(pairs["sep"]), torch.from_numpy(pairs["y"]))


def probe(name: str, train: EvalSet, target: EvalSet, device,
          standardize: bool = STANDARDIZE, out_dir: Path | None = None,
          open_test: bool = False) -> dict:
    """Fit the shared probe on `train` pairs and score it on `target` pairs."""
    _check_open(target.split, open_test)
    tr_emb, ev_emb = load_embeddings(train, name), load_embeddings(target, name)
    tr_pairs, ev_pairs = load_pairs(train), load_pairs(target)
    if train.probe_windows is not None:
        keep = np.isin(tr_pairs["window"], train.probe_windows)
        tr_pairs = {k: v[keep] for k, v in tr_pairs.items()}
    mu = sd = None
    if standardize:
        ends = np.concatenate([tr_emb[tr_pairs["sample"], tr_pairs["i"]],
                               tr_emb[tr_pairs["sample"], tr_pairs["j"]]]).astype(np.float64)
        mu, sd = ends.mean(0).astype(np.float32), (ends.std(0) + 1e-6).astype(np.float32)
    dim = tr_emb.shape[-1]
    t0 = time.time()
    head = fit_head(train.cfg, _pair_features(tr_emb, tr_pairs, mu, sd), device, d_model=dim)
    fit_s = time.time() - t0
    pred = predict(head, _pair_features(ev_emb, ev_pairs, mu, sd), device)
    metrics = contact_metrics(pred, ev_pairs["y"], ev_pairs["sep"])

    out_dir = out_dir or OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    save_predictions(out_dir / f"probe_predictions_{target.split}.npz", pred, ev_pairs["y"],
                     ev_pairs["sep"], ev_pairs["window"], target.keys)
    emb_meta = json.loads((target.dir / f"{name}.json").read_text())
    report = {"model": name, "split": target.split, "dim": int(dim),
              "embedding": {k: v for k, v in emb_meta.items() if k not in ("digest",)},
              "probe": {"train_pairs": int(tr_pairs["y"].size),
                        "train_samples": int(len(np.unique(tr_pairs["window"]))),
                        "seed": PROBE_SEED, "target": "log_oe", "standardize": standardize,
                        "fit_seconds": round(fit_s, 1)},
              "metrics": metrics}
    (out_dir / f"metrics_{target.split}.json").write_text(json.dumps(_json_safe(report), indent=2))
    return report


def reproduction_check(train: EvalSet, val: EvalSet, device, run: str = "full_seed1") -> dict:
    """Plumbing check: without standardisation this harness IS chromgraph.probe on
    neutral-local embeddings, so it must reproduce results/neutral_local/<run>."""
    ref_file = results_dir() / "neutral_local" / run / "probe_metrics.json"
    if not ref_file.exists() or not _cached(val, run):
        return {"run": run, "status": "skipped (reference or embeddings missing)"}
    ref = json.loads(ref_file.read_text())["settings"]["val/probe_hic_free"]["long"]["pearson"]
    rep = probe(run, train, val, device, standardize=False,
                out_dir=OUT / "_reproduction" / run)
    got = rep["metrics"]["long"]["pearson"]
    return {"run": run, "reference_long_r": ref, "harness_long_r": got,
            "abs_diff": abs(got - ref), "status": "ok" if abs(got - ref) < 5e-3 else "MISMATCH"}


# --------------------------------------------------------------------------- #
# decide
# --------------------------------------------------------------------------- #


def _rule():
    """scripts/decide.py -- the pre-registered bootstrap, imported, not copied."""
    spec = importlib.util.spec_from_file_location("chromgraph_decide_rule",
                                                  REPO_ROOT / "scripts" / "decide.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_pred(name: str, split: str) -> dict:
    z = np.load(OUT / name / f"probe_predictions_{split}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def _compare(rule, boot, x_stats: list, y_stats: list, label: str, level: float) -> dict:
    xs = [boot.r(s) for s in x_stats]
    ys = [boot.r(s) for s in y_stats]
    point = float(np.mean([p for p, _ in xs]) - np.mean([p for p, _ in ys]))
    dist = np.mean([b for _, b in xs], axis=0) - np.mean([b for _, b in ys], axis=0)
    q = 100 * (1 - level) / 2
    lo, hi = (float(v) for v in np.nanpercentile(dist, [q, 100 - q]))
    per_seed = [float(a[0] - b[0]) for a, b in zip(xs, ys)]
    wins = sum(d > 0 for d in per_seed)
    if lo > 0 and wins * 2 > len(per_seed):
        verdict = "chromgraphfm ahead"
    elif hi < 0 and wins * 2 < len(per_seed):
        verdict = "chromgraphfm behind"
    else:
        verdict = "no detectable difference"
    return {"comparison": label, "diff": point, "ci": [lo, hi], "ci_level": level,
            "per_seed_diff": per_seed, "seeds_ahead": f"{wins}/{len(per_seed)}", "verdict": verdict}


def decide(split: str = "val", models: tuple[str, ...] = DEFAULT_MODELS) -> dict:
    """Section 5 of the protocol: Full (seeds 1-3) vs each external model,
    long-range Pearson r, paired window bootstrap, Bonferroni CI."""
    rule = _rule()
    preds = {m: _load_pred(m, split) for m in models if (OUT / m / f"probe_predictions_{split}.npz").exists()}
    if split == "test":
        # each claim model's test result is opened only after its val decision exists
        decided = set()
        for f in OUT.glob("decision_val*.json"):
            decided |= {c.split(">")[1] for c in json.loads(f.read_text())["primary"]["comparisons"]}
        early = [m for m in CLAIM_MODELS if m in preds and m not in decided]
        if early:
            raise PermissionError(f"no val decision yet for {early}; decide on val first")
    missing = [m for m in CONFIRM_RUNS if m not in preds]
    if missing or not any(m in preds for m in CLAIM_MODELS):
        raise FileNotFoundError(f"predictions missing for {missing or CLAIM_MODELS}; "
                                "run the probe stage first")
    # A claim model still being embedded is decided later; the CI level stays the
    # pre-registered Bonferroni level for both comparisons, so an early decision on
    # one model is identical to the one made when both are present.
    keys = rule.union_keys(*preds.values())
    stats = {m: rule.window_stats(d, keys) for m, d in preds.items()}

    def block(sub_keys: list[str], rows: np.ndarray) -> dict:
        boot = rule.Bootstrap(sub_keys)
        full = [stats[r][rows] for r in CONFIRM_RUNS]
        res = {"n_windows": len(sub_keys), "long_r": {}, "comparisons": {}}
        for m in preds:
            p, dist = boot.r(stats[m][rows])
            lo, hi = np.nanpercentile(dist, [2.5, 97.5])
            res["long_r"][m] = {"r": p, "ci95": [float(lo), float(hi)]}
        for m in (m for m in CLAIM_MODELS if m in preds):
            res["comparisons"][f"full>{m}"] = _compare(
                rule, boot, full, [stats[m][rows]] * len(full), f"full>{m}", CI_LEVEL)
        ref = [m for m in REFERENCE_RUNS if m in preds]
        if len(ref) == len(CONFIRM_RUNS):     # reported, not decided
            res["comparisons"]["full>b0 (reference)"] = _compare(
                rule, boot, full, [stats[m][rows] for m in ref], "full>b0", 0.95)
        return res

    keys_arr = np.array(keys)
    out = {"rule": "docs/preregistration_external_contact.md", "split": split,
           "metric": "probe long-range (>=150 kb) Pearson r, DNA-only setting",
           "n_boot": rule.N_BOOT, "boot_seed": rule.BOOT_SEED,
           "pending": [m for m in CLAIM_MODELS if m not in preds],
           "primary": block(keys, np.arange(len(keys)))}
    # Pre-specified sensitivity: per chromosome (chr11 is an Evo2HiC training chromosome).
    out["per_chromosome"] = {}
    for chrom in sorted({k.split(":")[1] for k in keys}):
        rows = np.flatnonzero([k.split(":")[1] == chrom for k in keys])
        out["per_chromosome"][chrom] = block(keys_arr[rows].tolist(), rows)
    name = f"decision_{split}.json" if not out["pending"] else \
        f"decision_{split}_{'_'.join(m for m in CLAIM_MODELS if m in preds)}.json"
    (OUT / name).write_text(json.dumps(_json_safe(out), indent=2))
    return out


# --------------------------------------------------------------------------- #
# "best on task T": Full beats EVERY external model on T
# --------------------------------------------------------------------------- #

# The external rows of the "best" table (Section 9 of the protocol). HyenaDNA and
# NT-v2 enter in both forms the repository already has: window alone, and
# context-matched (+/-12 windows).
BEST_EXTERNALS = ("caduceus", "evo2hic", "hyenadna", "hyenadna_ctx", "nt", "nt_ctx")
TASK_FAMILIES = {"": "GM12878 per-window", "_k562": "K562 transfer", "_indep": "independent assays"}
INDEP_TASKS = ("repli_timing", "chiapet_anchor")


def best_across_tasks(split: str = "val") -> dict:
    """Collect every Full-vs-external decision (contact + window probes, DNA-only
    setting) and name the tasks on which Full beats all of them.

    A task counts as "best" only if every external model with a result on it was
    beaten under its own pre-registered rule; a missing comparison makes the task
    "incomplete", never "best"."""
    wp = results_dir() / "window_probes"
    test = "_test" if split == "test" else ""
    table: dict = {}

    contact = OUT / f"decision_{split}.json"
    if contact.exists():
        comps = json.loads(contact.read_text())["primary"]["comparisons"]
        table["contact_long_range"] = {m: comps[f"full>{m}"]["verdict"] == "chromgraphfm ahead"
                                       for m in CLAIM_MODELS if f"full>{m}" in comps}
        table["contact_long_range"]["_detail"] = {m: comps[f"full>{m}"] for m in CLAIM_MODELS
                                                  if f"full>{m}" in comps}
    for tag in TASK_FAMILIES:
        for m in BEST_EXTERNALS:
            f = wp / f"decision_window_probes_neutral{tag}{test}_vs_{m}.json"
            if not f.exists():
                continue
            for task, res in json.loads(f.read_text())["tasks"].items():
                row = table.setdefault(task, {"_detail": {}})
                row[m] = bool(res[f"full>{m}"]["pass"])
                row["_detail"][m] = res[f"full>{m}"]

    out = {"split": split, "setting": "ChromGraphFM DNA-only (Hi-C-free, neutral local)",
           "rule": "docs/preregistration_external_contact.md, Section 9", "tasks": {}}
    for task, row in table.items():
        models = [m for m in row if not m.startswith("_")]
        # HyenaDNA / NT-v2 were never fitted on the contact task or the independent assays
        expected = CLAIM_MODELS if task in ("contact_long_range",) + INDEP_TASKS else BEST_EXTERNALS
        missing = [m for m in expected if m not in models]
        status = ("incomplete" if missing else
                  "best" if all(row[m] for m in models) else "not best")
        out["tasks"][task] = {"status": status, "beats": [m for m in models if row[m]],
                              "does_not_beat": [m for m in models if not row[m]],
                              "missing": missing, "detail": row["_detail"]}
    out["best_on"] = [t for t, r in out["tasks"].items() if r["status"] == "best"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"best_{split}.json").write_text(json.dumps(_json_safe(out), indent=2))
    return out


# --------------------------------------------------------------------------- #
# run + report
# --------------------------------------------------------------------------- #


def embed_splits(models: tuple[str, ...], splits: tuple[str, ...], device="cuda",
                 batch_size: int = 4, log=print) -> dict:
    """Embedding stage only (DNA in, vectors out; no label is read)."""
    device = torch.device(device)
    cfg = data_config()
    return {s: embed(eval_set(cfg, s), list(models), device, batch_size, log=log) for s in splits}


def run(models: tuple[str, ...] = DEFAULT_MODELS, split: str = "val", device="cuda",
        open_test: bool = False, batch_size: int = 4, log=print) -> dict:
    _check_open(split, open_test)
    device = torch.device(device)
    cfg = data_config()
    train = eval_set(cfg, "train")
    target = eval_set(cfg, split)
    timing = {"train": embed(train, list(models), device, batch_size, log=log),
              split: embed(target, list(models), device, batch_size, log=log)}
    reports = {}
    for m in models:
        reports[m] = probe(m, train, target, device, open_test=open_test)
        long = reports[m]["metrics"].get("long", {})
        log(f"  {m:22s} long r = {long.get('pearson', float('nan')):.4f}  "
            f"(n = {long.get('n', 0)})")
    summary = {"split": split, "models": list(models), "embed_seconds": timing,
               "metrics": {m: r["metrics"] for m, r in reports.items()},
               "embedding": {m: r["embedding"] for m, r in reports.items()}}
    if split == "val" and "full_seed1" in models:
        summary["reproduction_check"] = reproduction_check(train, target, device)
        log(f"  reproduction check: {summary['reproduction_check']}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"summary_{split}.json").write_text(json.dumps(_json_safe(summary), indent=2))
    write_markdown(summary, OUT / f"summary_{split}.md")
    return summary


def write_markdown(summary: dict, path: Path) -> None:
    lines = [f"# External-model contact comparison ({summary['split']})", "",
             "Frozen DNA-only representations, identical probe. "
             "Protocol: docs/preregistration_external_contact.md.", "",
             "| model | dim | params | long r | medium r | short r | overall r | long AUPRC |",
             "|---|---|---|---|---|---|---|---|"]

    def f(x):
        return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"
    for m, met in summary["metrics"].items():
        e = summary["embedding"][m]
        lines.append(f"| {m} | {e.get('dim')} | {e.get('n_parameters', '—')} | "
                     f"{f(met.get('long', {}).get('pearson'))} | "
                     f"{f(met.get('medium', {}).get('pearson'))} | "
                     f"{f(met.get('short', {}).get('pearson'))} | "
                     f"{f(met.get('overall', {}).get('pearson'))} | "
                     f"{f(met.get('long', {}).get('auprc'))} |")
    path.write_text("\n".join(lines) + "\n")


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


# --------------------------------------------------------------------------- #
# benchmark: what the full run will cost, measured on a few real samples
# --------------------------------------------------------------------------- #


def bench(models: tuple[str, ...] = DEFAULT_MODELS, n_samples: int = 8, device="cuda",
          batch_size: int = 4, log=print) -> dict:
    """Embed `n_samples` real val samples with each model and extrapolate.

    Everything is timed on real data: the probe fit is timed on the real pairs
    and real embeddings of these samples, then scaled to the 311,135 training
    pairs (the fit is linear in the number of pairs)."""
    import shutil
    device = torch.device(device)
    cfg = data_config()
    counts = {s: len(eval_set(cfg, s).order) for s in ("train", "val", "test")}
    val = eval_set(cfg, "val")
    sub = EvalSet("bench", cfg, val.dataset, val.order[:n_samples], val.keys)
    shutil.rmtree(sub.dir, ignore_errors=True)
    t0 = time.time()
    secs = embed(sub, list(models), device, batch_size, log=log)
    wall = time.time() - t0
    widest = max(models, key=lambda m: json.loads((sub.dir / f"{m}.json").read_text())["dim"])
    pairs = load_pairs(sub)
    t1 = time.time()
    fit_head(cfg, _pair_features(load_embeddings(sub, widest), pairs), device,
             d_model=load_embeddings(sub, widest).shape[-1])
    # cost is per optimiser step (batch 4096, 20 epochs); first steps carry CUDA warm-up,
    # so this is an upper bound
    steps_full = 20 * -(-311_135 // 4096)
    steps_here = 20 * -(-pairs["y"].size // 4096)
    fit_s = (time.time() - t1) * steps_full / steps_here
    shutil.rmtree(sub.dir, ignore_errors=True)
    per_sample = {m: s / n_samples for m, s in secs.items()}
    return {"n_samples_timed": n_samples, "split_samples": counts,
            "seconds_per_sample": per_sample, "probe_fit_seconds_each": fit_s,
            "bench_wall_seconds": wall}
