"""Downstream per-window probes on frozen checkpoints (docs/preregistration_window_probes.md).

Tasks, labels from scripts/window_labels.py:
  T1 insulation   ridge regression, Pearson r
  T2 compartment  ridge regression (E1), Pearson r
  T3 boundary     class-balanced L2 logistic regression, AUPRC

    python scripts/window_probe.py fit --run full_seed1 [--run ...]   # one probe per run
    python scripts/window_probe.py fit --baseline gc                  # GC + N fraction
    python scripts/window_probe.py fit --baseline random              # untrained model, seed 1
    python scripts/window_probe.py decide                             # Section 5 rule, val
    add --neutral-local to fit/decide for the sequence-only setting (local strengths = 0.5)

Writes results/window_probes/<name>.npz (val predictions, tagged by sample)
and results/window_probes/<name>.json (metrics).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chromgraph.config import load_config, results_dir          # noqa: E402
from chromgraph.data import processed_root                       # noqa: E402
from chromgraph.evaluate import average_precision, pearson       # noqa: E402
from chromgraph.model import build_model                         # noqa: E402
from chromgraph.train import ShardDataset, collate, pick_device, to_device  # noqa: E402

TASKS = ("insulation", "compartment", "boundary",                     # T1-T3
         "h3k27ac", "h3k4me3", "h3k27me3", "ctcf", "dnase",            # T4-T8
         "expression")                                                  # T9
TASKS_GM = TASKS
TASKS_K562 = ("k562_insulation", "k562_compartment", "k562_boundary")   # Amendment 2
TASKS_INDEP = ("repli_timing", "chiapet_anchor")                         # Amendment 3
REGRESSION = ("insulation", "compartment", "expression", "k562_insulation", "k562_compartment",
              "repli_timing")
EXTERNAL = {"hyenadna": "LongSafari/hyenadna-small-32k-seqlen-hf",
            "nt": "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"}
# Embedded once by chromgraph/compare.py (real weights, own context handling;
# docs/preregistration_external_contact.md) and read here from its cache.
CACHED = ("caduceus", "evo2hic")
RIDGE_ALPHA, LOGIT_C = 1.0, 1.0
N_BOOT, BOOT_SEED, CI = 10_000, 20261008, 1 - 0.05 / 9       # Bonferroni over 9 tasks (Amendment 1)
OUT = results_dir() / "window_probes"
CONTEXT = 0                                         # windows of neighbour context for external models


def labels_for(cfg, chrom):
    d = processed_root(cfg) / "processed" / "GM12878" / f"{chrom}_{cfg.data.bin_size}"
    lab = dict(np.load(d / "window_labels.npz")) | dict(np.load(d / "encode_labels.npz"))
    for extra in ("k562_labels.npz", "indep_labels.npz"):
        if (d / extra).exists():
            lab |= dict(np.load(d / extra))
    return lab, np.load(d / "bins.npz")["usable"]


def neutral_local(batch):
    batch["edge_strength"] = torch.where(batch["edge_is_local"],
                                         torch.full_like(batch["edge_strength"], 0.5),
                                         batch["edge_strength"])
    return batch


@torch.no_grad()
def features(cfg, chroms, model, device, neutral: bool, baseline: str | None):
    """Per-window features plus labels for every usable window of `chroms`."""
    ds = ShardDataset(cfg, chroms, ["GM12878"], stride=cfg.data.nodes_per_sample)
    n = cfg.data.nodes_per_sample
    cache = {c: labels_for(cfg, c) for c in chroms}
    X, Y, S = [], {t: [] for t in TASKS}, []
    loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False,
                        collate_fn=collate, num_workers=4)
    if baseline in CACHED:
        from chromgraph import compare
        cached = compare.split_embeddings(baseline, chroms, ds)
    k = 0
    for batch in loader:
        b = batch["seq"].shape[0]
        if baseline == "kmer":                                        # review: k-mer / CpG baseline
            seq = batch["seq"].numpy().astype(np.int64)
            bb, nn, L = seq.shape
            flat = seq.reshape(bb * nn, L)
            ok = (flat[:, :-3] < 4) & (flat[:, 1:-2] < 4) & (flat[:, 2:-1] < 4) & (flat[:, 3:] < 4)
            code = flat[:, :-3] * 64 + flat[:, 1:-2] * 16 + flat[:, 2:-1] * 4 + flat[:, 3:]
            z = np.zeros((bb * nn, 257), np.float32)
            for r in range(bb * nn):
                c = np.bincount(code[r][ok[r]], minlength=256)
                z[r, :256] = c / max(1, c.sum())
                acgt = (flat[r] < 4).sum()
                cg = ((flat[r, :-1] == 1) & (flat[r, 1:] == 2)).sum()
                nc, ng = (flat[r] == 1).sum(), (flat[r] == 2).sum()
                z[r, 256] = cg * acgt / max(1, nc * ng)                  # CpG observed/expected
            z = z.reshape(bb, nn, 257)
        elif baseline in CACHED:
            z = np.asarray(cached[k:k + b], np.float32)
        elif baseline in EXTERNAL:
            z = hf_embed(model, batch["seq"])
            if CONTEXT:                                   # review: match ChromGraphFM's +-12-window reach
                pad = np.pad(z, ((0, 0), (CONTEXT, CONTEXT), (0, 0)), mode="edge")
                ctx = np.stack([pad[:, i:i + 2 * CONTEXT + 1].mean(1) for i in range(z.shape[1])], 1)
                z = np.concatenate([z, ctx], -1)
        elif baseline == "gc":
            seq = batch["seq"].numpy()
            acgt = (seq < 4).sum(-1)
            z = np.stack([((seq == 1) | (seq == 2)).sum(-1) / np.maximum(acgt, 1),
                          1 - acgt / seq.shape[-1]], -1)
        else:
            batch = to_device(batch, device)
            batch["late_fusion"] = cfg.train.arm == "b4_late_fusion"
            batch["fusion_hic"] = False
            if neutral:
                batch = neutral_local(batch)
            z = model(batch, mask_frac=0.0, use_structure=False).z.float().cpu().numpy()
        for s in range(b):
            _, chrom, start = ds.index[k + s]
            lab, usable = cache[chrom]
            idx = np.arange(start, start + n)
            keep = usable[idx].copy()
            X.append(z[s][keep])
            for t in TASKS:
                Y[t].append(lab[t][idx][keep])
            S.append(np.full(keep.sum(), k + s))
        k += b
    keys = np.array([f"{c}:{st}" for _, c, st in ds.index])
    return (np.concatenate(X).astype(np.float32), {t: np.concatenate(v) for t, v in Y.items()},
            np.concatenate(S), keys)


@torch.no_grad()
def hf_embed(hf, seq, chunk=32):
    """External DNA LM: each 5 kb window embedded on its own, mean of the last hidden layer."""
    tok, net, kind = hf
    b, n, length = seq.shape
    flat = seq.reshape(b * n, length).numpy()
    letters = np.array(list("ACGTN"))
    out = []
    for i in range(0, len(flat), chunk):
        texts = ["".join(letters[r]) for r in flat[i:i + chunk]]
        enc = tok(texts, return_tensors="pt", padding=True)
        ids = enc["input_ids"].to(net.device)
        mask = enc.get("attention_mask", torch.ones_like(enc["input_ids"])).to(net.device)
        if kind == "nt":
            # windows rich in N fall back to single-letter tokens (up to 5,000), so
            # run them a few at a time in bf16 to bound the attention matrix
            hs = []
            for k in range(0, len(ids), 4):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hs.append(net(ids[k:k + 4], attention_mask=mask[k:k + 4],
                                  output_hidden_states=True).hidden_states[-1].float())
            h = torch.cat(hs)
        else:
            h = net(ids).last_hidden_state
        m = mask.unsqueeze(-1).to(h.dtype)
        out.append(((h * m).sum(1) / m.sum(1)).float().cpu().numpy())
    return np.concatenate(out).reshape(b, n, -1)


def load_external(name, device):
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer
    mid = EXTERNAL[name]
    tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
    cls = AutoModelForMaskedLM if name == "nt" else AutoModel
    net = cls.from_pretrained(mid, trust_remote_code=True).to(device).eval()
    return tok, net, name


def ridge(X, y, alpha):
    Xc = np.c_[X, np.ones(len(X))]
    A = Xc.T @ Xc + alpha * np.diag(np.r_[np.ones(X.shape[1]), 0])
    return np.linalg.solve(A, Xc.T @ y)


def logistic(X, y, C, device):
    Xt = torch.as_tensor(np.c_[X, np.ones(len(X))], device=device, dtype=torch.float64)
    yt = torch.as_tensor(y, device=device, dtype=torch.float64)
    pos = yt.mean()
    w_s = torch.where(yt > 0.5, 0.5 / pos, 0.5 / (1 - pos))        # class-balanced
    w = torch.zeros(Xt.shape[1], device=device, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = C * (w_s * torch.nn.functional.binary_cross_entropy_with_logits(
            Xt @ w, yt, reduction="none")).sum() + 0.5 * (w[:-1] ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().cpu().numpy()


def fit(name, cfg, model, device, neutral, baseline):
    Xtr, Ytr, _, _ = features(cfg, cfg.data.chroms_train, model, device, neutral, baseline)
    Xva, Yva, Sva, keys = features(cfg, cfg.data.chroms_val, model, device, neutral, baseline)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    pred, metrics, W = {}, {}, {}
    Xva1 = np.c_[Xva, np.ones(len(Xva))]
    for t in TASKS:
        tr, va = np.isfinite(Ytr[t]), np.isfinite(Yva[t])      # each task has its own windows
        if t in REGRESSION:
            w = ridge(Xtr[tr], Ytr[t][tr], RIDGE_ALPHA)
        else:
            w = logistic(Xtr[tr], Ytr[t][tr], LOGIT_C, device)
        W[t] = w
        pred[t] = np.where(va, Xva1 @ w, np.nan)
        metrics[t] = {"n_val": int(va.sum()), "metric": "pearson" if t in REGRESSION else "auprc",
                      "value": metric(t, pred[t][va], Yva[t][va])}
        if t not in REGRESSION:
            metrics[t]["positive_rate"] = float(Yva[t][va].mean())
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", sample=Sva, keys=keys,
                        **{f"pred_{t}": pred[t].astype(np.float32) for t in TASKS},
                        **{f"true_{t}": Yva[t].astype(np.float32) for t in TASKS})
    # Test split: predictions are written but no metric is computed or printed
    # here; scripts/window_probe.py decide --split test opens them once.
    Xte, Yte, Ste, keys_te = features(cfg, cfg.data.chroms_test, model, device, neutral, baseline)
    Xte1 = np.c_[(Xte - mu) / sd, np.ones(len(Xte))]
    np.savez_compressed(OUT / f"{name}_test.npz", sample=Ste, keys=keys_te,
                        **{f"pred_{t}": np.where(np.isfinite(Yte[t]), Xte1 @ W[t], np.nan).astype(np.float32)
                           for t in TASKS},
                        **{f"true_{t}": Yte[t].astype(np.float32) for t in TASKS})
    rep = {"name": name, "neutral_local": neutral, "n_train": int(len(Xtr)),
           "n_val": int(len(Xva)), "metrics": metrics}
    (OUT / f"{name}.json").write_text(json.dumps(rep, indent=2))
    print(name, json.dumps(metrics), flush=True)
    if set(TASKS_GM) <= set(TASKS) and set(TASKS_K562) <= set(TASKS):
        split_task_sets(name)


def split_task_sets(name):
    """A fit over all tasks is stored as <name> (GM12878 tasks) and <name>_k562."""
    rep_all = json.loads((OUT / f"{name}.json").read_text())
    full = {part: dict(np.load(OUT / f"{name}{part}.npz")) for part in ("", "_test")}
    for sub, tasks in (("_k562", TASKS_K562), ("", TASKS_GM)):     # GM last: it overwrites <name>
        for part in ("", "_test"):
            d = full[part]
            keep = {k: d[k] for k in ("sample", "keys")} | \
                {f"{w}_{t}": d[f"{w}_{t}"] for t in tasks for w in ("pred", "true")}
            np.savez_compressed(OUT / f"{name}{sub}{part}.npz", **keep)
        rep = dict(rep_all)
        rep["metrics"] = {t: rep["metrics"][t] for t in tasks}
        (OUT / f"{name}{sub}.json").write_text(json.dumps(rep, indent=2))


# ------------------------------------------------------------------ decision --

def metric(t, p, y):
    ok = np.isfinite(y)
    return pearson(p[ok], y[ok]) if t in REGRESSION else average_precision(p[ok], y[ok])


def decide(neutral, split="val", vs=None):
    tag = {TASKS_K562: "_k562", TASKS_INDEP: "_indep"}.get(TASKS, "")
    suf = ("_neutral" if neutral else "") + tag + ("_test" if split == "test" else "")
    arms = {"full": "full", "b3": "b3_shuffled_hic", "b0": "b0_dna_only", "b1": "b1_random_graph"}
    if vs:                                              # only Full is compared with an external model
        arms = {"full": arms["full"]}
    runs = {a: [np.load(OUT / f"{r}_seed{s}{suf}.npz") for s in (1, 2, 3)] for a, r in arms.items()}
    pairs = (("full", "b0"), ("full", "b1"), ("full", "b3"))
    if vs:                                              # Amendment 2: external reference
        ext = np.load(OUT / f"baseline_{vs}{tag}{'_test' if split == 'test' else ''}.npz")
        runs = {"full": runs["full"], vs: [ext, ext, ext]}
        pairs = (("full", vs),)
    n_s = len(runs["full"][0]["keys"])
    rng = np.random.default_rng(BOOT_SEED)
    boots = [rng.integers(0, n_s, n_s) for _ in range(N_BOOT)]
    lo_q, hi_q = (1 - CI) / 2, 1 - (1 - CI) / 2

    def per_sample_index(d):
        order = np.argsort(d["sample"], kind="stable")
        starts = np.searchsorted(d["sample"][order], np.arange(n_s))
        ends = np.searchsorted(d["sample"][order], np.arange(n_s), side="right")
        return order, starts, ends

    def score(d, t, bs=None):
        if bs is None:
            return metric(t, d[f"pred_{t}"], d[f"true_{t}"])
        order, st, en = d["_idx"]
        sel = np.concatenate([order[st[i]:en[i]] for i in bs])
        return metric(t, d[f"pred_{t}"][sel], d[f"true_{t}"][sel])

    for a in runs:
        runs[a] = [dict(d) | {"_idx": per_sample_index(d)} for d in runs[a]]
    out = {"rule": "docs/preregistration_window_probes.md", "ci": CI, "n_boot": N_BOOT,
           "neutral_local": neutral, "tasks": {}}
    for t in TASKS:
        res = {}
        for x, y in pairs:
            per_seed = [score(dx, t) - score(dy, t) for dx, dy in zip(runs[x], runs[y])]
            diffs = np.array([np.mean([score(dx, t, bs) - score(dy, t, bs)
                                       for dx, dy in zip(runs[x], runs[y])]) for bs in boots])
            lo, hi = np.quantile(diffs, [lo_q, hi_q])
            ahead = sum(d > 0 for d in per_seed)
            res[f"{x}>{y}"] = {"diff": float(np.mean(per_seed)), "ci": [float(lo), float(hi)],
                               "per_seed": per_seed, "seeds_ahead": f"{ahead}/3",
                               "pass": bool(lo > 0 and ahead >= 2)}
            print(f"{t:12s} {x}>{y}  {np.mean(per_seed):+.4f}  [{lo:+.4f}, {hi:+.4f}]  "
                  f"{ahead}/3  {'PASS' if res[f'{x}>{y}']['pass'] else 'fail'}", flush=True)
        res["claim_W"] = bool(not vs and res["full>b0"]["pass"] and res["full>b1"]["pass"])
        out["tasks"][t] = res
    out["claim_W"] = [t for t in TASKS if out["tasks"][t]["claim_W"]]
    out["ci"] = CI
    name = f"decision_window_probes{suf}" + (f"_vs_{vs}" if vs else "")
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=2))
    print("Claim W holds on:", out["claim_W"] or "no task")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("fit", "decide"))
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--baseline", choices=("gc", "kmer", "random", "hyenadna", "nt") + CACHED)
    ap.add_argument("--tasks", default="gm", choices=("gm", "k562", "indep", "all"))
    ap.add_argument("--vs", choices=("hyenadna", "nt", "hyenadna_ctx", "nt_ctx") + CACHED,
                    help="decide: full vs an external model")
    ap.add_argument("--neutral-local", action="store_true")
    ap.add_argument("--context", type=int, default=0, help="external models: mean of +-k neighbour windows")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--split", default="val", choices=("val", "test"))
    args = ap.parse_args()
    global TASKS, CI, CONTEXT
    CONTEXT = args.context
    TASKS = {"gm": TASKS_GM, "k562": TASKS_K562, "indep": TASKS_INDEP,
             "all": TASKS_GM + TASKS_K562}[args.tasks]
    CI = 1 - 0.05 / len({"k562": TASKS_K562, "indep": TASKS_INDEP}.get(args.tasks, TASKS_GM))
    if args.mode == "decide":
        decide(args.neutral_local, args.split, args.vs)
        return 0
    device = pick_device(args.device)
    suf = ("_neutral" if args.neutral_local else "") + {"k562": "_k562", "indep": "_indep"}.get(args.tasks, "")
    if args.baseline:
        cfg = load_config(results_dir() / "full_seed1" / "run_config.yaml")
        model = None
        if args.baseline == "random":
            torch.manual_seed(1)
            model = build_model(cfg).to(device).eval()
        elif args.baseline in EXTERNAL:
            model = load_external(args.baseline, device)
        fit(f"baseline_{args.baseline}{'_ctx' if CONTEXT else ''}{suf}", cfg, model, device, args.neutral_local,
            None if args.baseline == "random" else args.baseline)
    for run in args.run:
        cfg = load_config(results_dir() / run / "run_config.yaml")
        model = build_model(cfg).to(device)
        state = torch.load(results_dir() / run / "checkpoint.pt", map_location=device,
                           weights_only=False)
        model.load_state_dict(state["model"])
        model.eval()
        fit(f"{run}{suf}", cfg, model, device, args.neutral_local, None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
