"""Labels from assays independent of the pretraining Hi-C (Amendment 3).

    python scripts/indep_labels.py

repli_timing    mean 2-stage Repli-seq normalized count over each 5 kb window (4DNFIIMJQ8NT)
chiapet_anchor  1 if the window holds an anchor of a ChIA-PET interaction spanning >= 25 kb (4DNFI9SL1WSF)
Writes <processed>/GM12878/<chrom>_5000/indep_labels.npz.
"""

from __future__ import annotations

import gzip
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chromgraph.config import load_config, results_dir   # noqa: E402
from chromgraph.data import processed_root                # noqa: E402

RAW = Path("data/raw/indep")
REPLI = ("4DNFIIMJQ8NT", "https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/"
         "d8086029-7118-4374-bf8f-43a4d4e9d266/4DNFIIMJQ8NT.bedGraph.gz")
CHIAPET = ("4DNFI9SL1WSF", "https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/"
           "ab8c3eaa-27ed-4700-aaad-cc52c0163021/4DNFI9SL1WSF.bedpe.gz")
MIN_SPAN = 25_000
MIN_PET = 2                                       # Amendment 3 fix: singletons are noise


def fetch(acc_url, suffix):
    acc, url = acc_url
    dest = RAW / f"{acc}{suffix}"
    if not dest.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=600) as r, open(dest.with_suffix(".part"), "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        dest.with_suffix(".part").rename(dest)
    return dest


def main() -> int:
    cfg = load_config("configs/base.yaml")
    w = cfg.data.bin_size
    repli, anchors = {}, {}
    for line in gzip.open(fetch(REPLI, ".bedGraph.gz"), "rt"):
        if line.startswith(("track", "#")):
            continue
        c, s, e, v = line.split()[:4]
        repli.setdefault(c, []).append((int(s), int(e), float(v)))
    n_int = 0
    for line in gzip.open(fetch(CHIAPET, ".bedpe.gz"), "rt"):
        if line.startswith("#"):
            continue
        p = line.split("\t")
        if p[0] != p[3]:
            continue
        a, b = (int(p[1]) + int(p[2])) // 2, (int(p[4]) + int(p[5])) // 2
        if abs(b - a) < MIN_SPAN or int(p[6]) < MIN_PET:
            continue
        n_int += 1
        anchors.setdefault(p[0], []).extend([a, b])
    summary = {"chiapet_interactions_used": n_int}
    for chrom in cfg.data.chroms_train + cfg.data.chroms_val + cfg.data.chroms_test:
        d = processed_root(cfg) / "processed" / "GM12878" / f"{chrom}_{w}"
        n = len(np.load(d / "bins.npz")["usable"])
        tot, cov = np.zeros(n), np.zeros(n)
        for s, e, v in repli.get(chrom, []):
            for b in range(s // w, min(n, (e - 1) // w + 1)):
                ov = min(e, (b + 1) * w) - max(s, b * w)
                tot[b] += v * ov
                cov[b] += ov
        rt = np.where(cov > 0, tot / np.maximum(cov, 1), np.nan).astype(np.float32)
        anc = np.zeros(n, np.float32)
        for x in anchors.get(chrom, []):
            if x // w < n:
                anc[x // w] = 1.0
        np.savez_compressed(d / "indep_labels.npz", repli_timing=rt, chiapet_anchor=anc)
        summary[chrom] = {"repli_finite": float(np.isfinite(rt).mean()), "anchor_rate": float(anc.mean())}
        print(chrom, summary[chrom], flush=True)
    (results_dir() / "window_probes" / "indep_label_sources.json").write_text(json.dumps(
        {"repli_seq": REPLI, "chiapet": CHIAPET, "min_span": MIN_SPAN, "min_pet": MIN_PET, "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
