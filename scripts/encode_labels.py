"""ENCODE per-window labels, Amendment 1 of docs/preregistration_window_probes.md.

    python scripts/encode_labels.py

T4-T8: 1 if the 5 kb window overlaps >= 1 peak of the fixed accession, else 0.
T9:    log1p(TPM) of the highest-TPM gene whose GENCODE v29 TSS lies in the
       window; NaN where no TSS lies in the window.
Writes <processed>/GM12878/<chrom>_5000/encode_labels.npz and
results/window_probes/label_sources.json.
"""

from __future__ import annotations

import gzip
import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chromgraph.config import load_config, results_dir   # noqa: E402
from chromgraph.data import processed_root                # noqa: E402

PEAKS = {"h3k27ac": "ENCFF367KIF", "h3k4me3": "ENCFF188SZS", "h3k27me3": "ENCFF695ETB",
         "ctcf": "ENCFF797SDL", "dnase": "ENCFF759OLD"}
RNA = "ENCFF395EXV"
GENCODE = ("https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_29/"
           "gencode.v29.basic.annotation.gtf.gz")
RAW = Path("data/raw/encode")


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    return dest


def enc_url(acc: str, ext: str) -> str:
    return f"https://www.encodeproject.org/files/{acc}/@@download/{acc}.{ext}"


def gencode_tss() -> dict:
    """gene_id (no version) -> (chrom, tss). Streams the GTF; keeps gene lines only."""
    out = RAW / "gencode_v29_genes_tss.tsv"
    if not out.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(GENCODE, timeout=600) as r, \
                gzip.open(r, "rt") as g, open(out, "w") as f:
            for line in g:
                if line.startswith("#"):
                    continue
                p = line.split("\t", 9)
                if p[2] != "gene":
                    continue
                gid = p[8].split('gene_id "', 1)[1].split('"', 1)[0].split(".")[0]
                tss = int(p[3]) - 1 if p[6] == "+" else int(p[4]) - 1
                f.write(f"{gid}\t{p[0]}\t{tss}\n")
    tss = {}
    for line in open(out):
        gid, chrom, pos = line.split()
        tss[gid] = (chrom, int(pos))
    return tss


def main() -> int:
    cfg = load_config("configs/base.yaml")
    w = cfg.data.bin_size
    peaks = {}
    for task, acc in PEAKS.items():
        path = fetch(enc_url(acc, "bed.gz"), RAW / f"{acc}.bed.gz")
        rows = [l.split("\t")[:3] for l in gzip.open(path, "rt")]
        peaks[task] = rows
        print(task, acc, len(rows), "peaks", flush=True)

    rna = fetch(enc_url(RNA, "tsv"), RAW / f"{RNA}.tsv")
    tpm = {}
    with open(rna) as f:
        header = f.readline().rstrip("\n").split("\t")
        gi, ti = header.index("gene_id"), header.index("TPM")
        for line in f:
            p = line.rstrip("\n").split("\t")
            if p[gi].startswith("ENSG"):
                tpm[p[gi].split(".")[0]] = float(p[ti])
    tss = gencode_tss()
    print("genes with TPM and TSS:", sum(g in tss for g in tpm), flush=True)

    chroms = cfg.data.chroms_train + cfg.data.chroms_val + cfg.data.chroms_test
    summary = {}
    for chrom in chroms:
        d = processed_root(cfg) / "processed" / "GM12878" / f"{chrom}_{w}"
        n = len(np.load(d / "bins.npz")["usable"])
        lab = {}
        for task, rows in peaks.items():
            y = np.zeros(n, np.float32)
            for c, s, e in rows:
                if c == chrom:
                    y[int(s) // w: min(n, (int(e) - 1) // w + 1)] = 1.0
            lab[task] = y
        expr = np.full(n, np.nan, np.float32)
        for gid, v in tpm.items():
            if gid in tss and tss[gid][0] == chrom:
                b = tss[gid][1] // w
                if b < n:
                    lv = np.log1p(v)
                    expr[b] = lv if np.isnan(expr[b]) else max(expr[b], lv)
        lab["expression"] = expr
        np.savez_compressed(d / "encode_labels.npz", **lab)
        summary[chrom] = {t: float(np.nanmean(v)) for t, v in lab.items()} | \
            {"expression_windows": int(np.isfinite(expr).sum())}
        print(chrom, summary[chrom], flush=True)

    out = results_dir() / "window_probes"
    out.mkdir(parents=True, exist_ok=True)
    (out / "label_sources.json").write_text(json.dumps(
        {"peaks": PEAKS, "rna": RNA, "gencode": GENCODE,
         "rule": "docs/preregistration_window_probes.md Amendment 1", "summary": summary},
        indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
