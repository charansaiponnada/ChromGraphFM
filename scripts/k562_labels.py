"""K562 per-window 3D labels from 4DN processed files (Amendment 2).

    python scripts/k562_labels.py

k562_insulation   mean of the 4DN insulation bigWig over each 5 kb bin
k562_compartment  mean of the 4DN compartment (E1) bigWig over each 5 kb bin
k562_boundary     1 if a 4DN boundary call lies within +-1 bin, else 0
Writes <processed>/GM12878/<chrom>_5000/k562_labels.npz (stored beside the
sequence because the windows are the same hg38 bins).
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
from chromgraph.data import load_manifest, processed_root  # noqa: E402

RAW = Path("data/raw/k562")
# The portal's @@download returns 403 without a session; the open-data mirror is public.
OPEN = {
    "insulation": "https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/e6af9802-c6b9-4db7-bb1f-7a8070c931a0/4DNFIXU7QLG6.bw",
    "compartments": "https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/1643fcdf-1258-4684-a835-89eb19ad5654/4DNFIWUAO2QI.bw",
    "boundaries": "https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/76dc2907-2bdc-4e78-87aa-dc0fcd0ab993/4DNFI4EFYN3Q.bed.gz",
}


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    return dest


def main() -> int:
    import pyBigWig

    cfg = load_config("configs/base.yaml")
    w = cfg.data.bin_size
    k = load_manifest()["cell_lines"]["K562"]
    ins = pyBigWig.open(str(fetch(OPEN["insulation"], RAW / "insulation.bw")))
    comp = pyBigWig.open(str(fetch(OPEN["compartments"], RAW / "compartments.bw")))
    bnd = [l.split("\t")[:3] for l in gzip.open(fetch(OPEN["boundaries"], RAW / "boundaries.bed.gz"), "rt")
           if not l.startswith(("#", "track"))]
    summary = {}
    for chrom in cfg.data.chroms_train + cfg.data.chroms_val + cfg.data.chroms_test:
        d = processed_root(cfg) / "processed" / "GM12878" / f"{chrom}_{w}"
        n = len(np.load(d / "bins.npz")["usable"])
        lab = {}
        for name, bw in (("k562_insulation", ins), ("k562_compartment", comp)):
            v = np.full(n, np.nan, np.float32)
            if chrom in bw.chroms():
                m = min(n, bw.chroms()[chrom] // w)
                v[:m] = np.array(bw.stats(chrom, 0, m * w, nBins=m, type="mean"), dtype=float)
            lab[name] = v
        b = np.zeros(n, np.float32)
        for c, s, e in bnd:
            if c == chrom:
                mid = (int(s) + int(e)) // 2 // w
                b[max(0, mid - 1):min(n, mid + 2)] = 1.0
        b[~np.isfinite(lab["k562_insulation"])] = np.nan
        lab["k562_boundary"] = b
        np.savez_compressed(d / "k562_labels.npz", **lab)
        summary[chrom] = {t: float(np.nanmean(v)) for t, v in lab.items()} | \
            {"finite_ins": float(np.isfinite(lab["k562_insulation"]).mean())}
        print(chrom, summary[chrom], flush=True)
    (results_dir() / "window_probes" / "k562_label_sources.json").write_text(json.dumps(
        {"insulation": k["insulation_bw"], "compartments": k["compartments_bw"],
         "boundaries": k["boundaries_bed"], "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
