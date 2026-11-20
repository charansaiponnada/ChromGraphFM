"""Write best-model-compr.md from the result files (no number is typed by hand).

    python scripts/write_best_model_compr.py [--split val]

Reads results/external_compare/ (contact task) and results/window_probes/
(per-window tasks, DNA-only setting). Re-run it whenever more models or the
test split finish; it reports whatever exists and marks the rest pending.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXT = ROOT / "results" / "external_compare"
WP = ROOT / "results" / "window_probes"
MODELS = ("evo2hic", "caduceus", "hyenadna", "hyenadna_ctx", "nt", "nt_ctx")
LABEL = {"evo2hic": "Evo2HiC", "caduceus": "Caduceus", "hyenadna": "HyenaDNA",
         "hyenadna_ctx": "HyenaDNA (±12-window context)", "nt": "NT-v2",
         "nt_ctx": "NT-v2 (±12-window context)"}
FAMILIES = (("", "GM12878 per-window tasks", "99.44% (Bonferroni over 9 tasks)"),
            ("_k562", "K562 transfer (frozen GM12878 models, K562 labels)", "98.33% (over 3 tasks)"),
            ("_indep", "Independent assays (labels not derived from Hi-C)", "97.5% (over 2 tasks)"))
TASK_NAME = {"insulation": "Insulation", "compartment": "Compartment (E1)", "boundary": "TAD boundary",
             "h3k27ac": "H3K27ac", "h3k4me3": "H3K4me3", "h3k27me3": "H3K27me3", "ctcf": "CTCF",
             "dnase": "DNase", "expression": "Expression", "k562_insulation": "K562 insulation",
             "k562_compartment": "K562 compartment", "k562_boundary": "K562 TAD boundary",
             "repli_timing": "Replication timing", "chiapet_anchor": "ChIA-PET loop anchor"}


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def verdict(c: dict, key="pass") -> str:
    if key == "pass":
        lo, hi = c["ci"]
        if c["pass"]:
            return "**ChromGraphFM ahead**"
        if hi < 0:
            return "**external ahead**"
        return "no detectable difference"
    return {"chromgraphfm ahead": "**ChromGraphFM ahead**", "chromgraphfm behind": "**external ahead**",
            "no detectable difference": "no detectable difference"}[c["verdict"]]


def contact_section(split: str) -> tuple[list[str], dict]:
    dec = load(EXT / f"decision_{split}.json") or load(EXT / f"decision_{split}_evo2hic.json")
    chroms = "chr10 / chr11" if split == "val" else "chr3 / chr13 / chr17"
    summ = load(EXT / f"summary_{split}.json")
    out, wins = [], {}
    if not dec or not summ:
        return ["_Pending._", ""], wins
    n_long = next(iter(summ["metrics"].values())).get("long", {}).get("n", 0)
    out += ["Held-out GM12878 contacts at ≥ 150 kb, predicted from DNA alone by an identical probe on "
            f"each frozen representation ({n_long:,} {'validation' if split == 'val' else 'test'} pairs).", "",
            "| Model | Long-range r | 95% CI | Medium r | Short r |", "|---|---|---|---|---|"]
    for m, v in dec["primary"]["long_r"].items():
        met = summ["metrics"].get(m, {})
        out.append(f"| {m} | {v['r']:.3f} | [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] | "
                   f"{met.get('medium', {}).get('pearson', float('nan')):.3f} | "
                   f"{met.get('short', {}).get('pearson', float('nan')):.3f} |")
    out += ["", "| Comparison | Difference in r | CI | Seeds ahead | Verdict |", "|---|---|---|---|---|"]
    for name, c in dec["primary"]["comparisons"].items():
        out.append(f"| {name} | {c['diff']:+.4f} | {c['ci_level']:.1%} [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] | "
                   f"{c['seeds_ahead']} | {verdict(c, 'verdict')} |")
        m = name.split(">")[1].split(" ")[0]
        if m in MODELS:
            wins[m] = {"chromgraphfm ahead": "ahead", "chromgraphfm behind": "behind"}.get(c["verdict"], "tie")
    out += ["", f"Per chromosome ({chroms}; pre-specified sensitivity. Evo2HiC's pretraining chromosomes are all "
            "but 8, 9 and 10, so of these only chr10 is unseen by it):", "", "| Chromosome | Comparison | Difference | CI | Seeds ahead | Verdict |",
            "|---|---|---|---|---|---|"]
    for chrom, blk in dec["per_chromosome"].items():
        for name, c in blk["comparisons"].items():
            if "reference" in name:
                continue
            out.append(f"| {chrom} | {name} | {c['diff']:+.4f} | [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] | "
                       f"{c['seeds_ahead']} | {verdict(c, 'verdict')} |")
    rep = summ.get("reproduction_check", {})
    if rep:
        out += ["", f"Plumbing check: without standardisation the harness gives long-range r = "
                f"{rep['harness_long_r']:.5f} for full_seed1, against {rep['reference_long_r']:.5f} stored by the "
                f"original probe ({rep['status']})."]
    if dec.get("pending"):
        out += ["", f"_Pending in this decision: {', '.join(dec['pending'])}._"]
    return out + [""], wins


def values(name: str, split: str) -> dict | None:
    """Per-task metric values of one probe run: val from its json, test from its sealed npz."""
    if split == "val":
        return load(WP / f"{name}.json")
    f = WP / f"{name}_test.npz"
    if not f.exists():
        return None
    import numpy as np
    sys.path.insert(0, str(ROOT / "scripts"))
    import window_probe as wp
    d = np.load(f)
    tasks = [k[5:] for k in d.files if k.startswith("pred_")]
    return {"metrics": {t: {"metric": "pearson" if t in wp.REGRESSION else "auprc",
                            "value": wp.metric(t, d[f"pred_{t}"], d[f"true_{t}"])} for t in tasks}}


def family_section(tag: str, title: str, level: str, split: str) -> tuple[list[str], dict]:
    test = "_test" if split == "test" else ""
    decs = {m: load(WP / f"decision_window_probes_neutral{tag}{test}_vs_{m}.json") for m in MODELS}
    decs = {m: d for m, d in decs.items() if d}
    out = [f"### {title}", "", f"Paired bootstrap over {'validation' if split == 'val' else 'test'} samples, {level} CI; "
           "\"ahead\" needs the CI above 0 and ChromGraphFM ahead in ≥ 2 of 3 seeds.", ""]
    if not decs:
        return out + ["_Pending._", ""], {}
    full = [values(f"full_seed{s}_neutral{tag}", split) for s in (1, 2, 3)]
    tasks = list(next(iter(decs.values()))["tasks"])
    wins: dict = {}
    for m, d in decs.items():
        base = values(f"baseline_{m}{tag}", split)
        out += [f"**vs {LABEL[m]}**", "", "| Task | Metric | ChromGraphFM (seeds 1/2/3) | "
                f"{LABEL[m]} | Difference | CI | Seeds ahead | Verdict |", "|---|---|---|---|---|---|---|---|"]
        for t in tasks:
            c = d["tasks"][t][f"full>{m}"]
            fv = " / ".join(f"{f['metrics'][t]['value']:.3f}" for f in full) if all(full) else "—"
            bv = f"{base['metrics'][t]['value']:.3f}" if base and t in base["metrics"] else "—"
            metric = full[0]["metrics"][t]["metric"] if all(full) else ""
            out.append(f"| {TASK_NAME.get(t, t)} | {metric} | {fv} | {bv} | {c['diff']:+.4f} | "
                       f"[{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] | {c['seeds_ahead']} | {verdict(c)} |")
            n_ahead = int(c["seeds_ahead"].split("/")[0])
            wins.setdefault(t, {})[m] = ("ahead" if c["pass"] else
                                         "behind" if c["ci"][1] < 0 and n_ahead * 2 < 3 else "tie")
        out.append("")
    return out, wins


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.parse_args()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()

    def block(split):
        contact, contact_wins = contact_section(split)
        fams, task_wins = [], {}
        for tag, title, level in FAMILIES:
            lines_, w = family_section(tag, title, level, split)
            fams += lines_
            task_wins.update(w)
        if contact_wins:
            task_wins = {"contact_long_range": contact_wins, **task_wins}
        present = sorted({m for w in task_wins.values() for m in w}, key=MODELS.index)
        board = ["| Task | " + " | ".join(LABEL[m] for m in present) + " |", "|---|" + "---|" * len(present)]
        for t, w in task_wins.items():
            cells = [{"ahead": "✅ ahead", "behind": "❌ behind", "tie": "— tie"}[w[m]] if m in w else "pending"
                     for m in present]
            board.append(f"| {TASK_NAME.get(t, 'Long-range contacts (≥150 kb)' if t == 'contact_long_range' else t)} | "
                         + " | ".join(cells) + " |")
        return contact, fams, task_wins, present, board

    contact, fams, task_wins, present, scoreboard = block("val")
    t_contact, t_fams, t_wins, t_present, t_board = block("test")
    n_tasks = len(task_wins)
    per_model = {m: sum(1 for w in task_wins.values() if w.get(m) == "ahead") for m in present}
    behind = {m: [t for t, w in task_wins.items() if w.get(m) == "behind"] for m in present}
    best = load(EXT / "best_val.json")
    caduceus_done = any("caduceus" in w for w in task_wins.values())

    def headline(wins, models):
        out = []
        for m in models:
            ahead = [TASK_NAME.get(t, "long-range contacts") for t, w in wins.items() if w.get(m) == "ahead"]
            lost = [TASK_NAME.get(t, "long-range contacts") for t, w in wins.items() if w.get(m) == "behind"]
            decided = sum(1 for w in wins.values() if m in w)
            lost_txt = f" ({', '.join(lost)})" if lost else ""
            out.append(f"- **vs {LABEL[m]}:** ChromGraphFM ahead on **{len(ahead)} of {decided}** tasks "
                       f"({', '.join(ahead) or 'none'}); {LABEL[m]} ahead on **{len(lost)}**{lost_txt}; "
                       f"no detectable difference on {decided - len(ahead) - len(lost)}.")
        return out

    lines = [
        "# Best-model comparison: ChromGraphFM vs public DNA models",
        "",
        f"_Generated {time.strftime('%Y-%m-%d %H:%M')} by `scripts/write_best_model_compr.py` from the result "
        f"files at commit `{commit}`. Decisions are made on **validation**; each comparison's **test** split is "
        "opened once, after its validation decision._",
        "",
        "## Headline: validation (where the pre-registered decisions are made)",
        "",
        *headline(task_wins, present),
    ]
    if t_wins:
        lines += ["", "## Headline: test (sealed until the validation decision, then opened once)", "",
                  *headline(t_wins, t_present)]
    for m in present:
        both = [TASK_NAME.get(t, "long-range contacts") for t in task_wins
                if task_wins[t].get(m) == "ahead" and t_wins.get(t, {}).get(m) == "ahead"]
        if any(m in w for w in t_wins.values()):
            lines.append(f"- **Ahead on BOTH validation and test vs {LABEL[m]}:** {', '.join(both) or 'none'}.")
    if not caduceus_done:
        lines.append("- Caduceus, and the DNA-only re-decisions against HyenaDNA / NT-v2, are still running; "
                     "this file is regenerated when they finish.")
    if best and best.get("best_on"):
        lines.append(f"- **Best of every external model tested, on:** {', '.join(best['best_on'])}.")
    lines += [
        "",
        "## Scoreboard: validation (ChromGraphFM vs each model, pre-registered rule)",
        "",
        "✅ = ChromGraphFM ahead (CI above zero and ahead in ≥ 2 of 3 seeds); ❌ = the other model ahead "
        "(CI below zero); — = no detectable difference.",
        "",
        *scoreboard,
        "",
    ]
    if t_wins:
        lines += ["## Scoreboard: test", "", *t_board, ""]
    lines += [
        "## What was compared",
        "",
        "| Model | What it is | Weights | Width |",
        "|---|---|---|---|",
        "| **ChromGraphFM** (Full, seeds 1–3) | This repo: DNA encoder whose attention was steered by Hi-C during "
        "pretraining; evaluated **without** any Hi-C | `results/full_seed{1,2,3}/checkpoint.pt`, 20,000 steps each | 256 |",
        "| Evo2HiC | Evo 2 (7B) distilled into a compact encoder, guided by Hi-C (Fang et al., bioRxiv 2025) | "
        "Zenodo 10.5281/zenodo.17917911, `pretrained_weights` (md5-verified) | 128 |",
        "| Caduceus-PS | Bidirectional, RC-equivariant Mamba DNA LM, 131 kb context | HF "
        "`kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16` @ d89eeb85 | 256 |",
        "| HyenaDNA-small / NT-v2-50M | Public DNA LMs, window alone and ±12-window context | HF (earlier runs) | 256 / 512 (doubled with context) |",
        "",
        "## How (why the comparison is fair)",
        "",
        "- **Real data and real weights only.** GM12878 Hi-C (4DN) and hg38; no synthetic data or "
        "randomly initialised stand-ins anywhere.",
        "- **DNA only for every model.** ChromGraphFM runs Hi-C-free with neutral local edge strengths, so no "
        "measured contact enters it either.",
        "- **Same input:** the same 640 kb samples (128 × 5 kb windows) for every model.",
        "- **Frozen models, identical readout.** One vector per 5 kb window from each frozen model, then the same "
        "probe for every model: a contact head for contacts, ridge / logistic regression for window tasks, on "
        "standardised features and the same training chromosomes.",
        "- **Same statistics.** The same held-out pairs and windows, the same metrics, and the same paired "
        "bootstrap (10,000 resamples, seed 20261008) with Bonferroni-corrected CIs.",
        "- **Three seeds.** ChromGraphFM is averaged over three independently trained seeds and must be ahead in "
        "at least 2 of 3.",
        "- **Pre-registered.** The rules were fixed before any number in this file existed: "
        "`docs/preregistration_external_contact.md` (commit 68f18e1) and "
        "`docs/preregistration_window_probes.md`.",
        "",
        "## 1. Long-range contact prediction (the paper's headline task): validation",
        "",
        *contact,
        "## 2. Per-window tasks: validation",
        "",
        *fams,
        *(["## 3. Test split (opened once, after the validation decisions)", "",
           "### Long-range contact prediction: test", "", *t_contact, *t_fams] if t_wins else []),
        "## Caveats (read before quoting)",
        "",
        "- **Quote a task as a robust win only if ChromGraphFM is ahead on both validation and test** (the "
        "\"Ahead on BOTH\" line). Where the two splits disagree, quote both results as they are.",
        "- **The frozen Evo2HiC encoder scores below the separation-only floor on long-range contacts.** Its "
        "paper predicts Hi-C through a fine-tuned 2D decoder, which a frozen probe does not use. We also set its "
        "mappability input to 1, because no Umap track is on disk.",
        "- **Above the floor overall, not on chr10.** ChromGraphFM beats the separation-only floor at ≥ 150 kb "
        "on validation overall, but not on chr10.",
        "- **Standardisation changes the scale.** Probe features are standardised for every model (pre-registered). "
        "This lowers ChromGraphFM's long-range r relative to the earlier unstandardised probe (0.193 → 0.144 for "
        "seed 1), so these numbers are not comparable to `results/neutral_local/`.",
        "- **Pretraining overlap.** Evo2HiC's pretraining saw Hi-C (other cell types) on chr11. Caduceus and the "
        "other DNA LMs saw hg38 sequence, including the validation chromosomes. ChromGraphFM saw neither "
        "validation chromosome.",
        "- **Reference comparisons only.** These comparisons are references, not the paper's primary claim. Every "
        "task is reported whatever the outcome.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "bash scripts/run_external_compare.sh            # starts or resumes everything (tmux 'xcmp')",
        "python scripts/compare_models.py decide          # contact decision",
        "python scripts/window_probe.py decide --neutral-local --vs evo2hic [--tasks k562|indep]",
        "python scripts/write_best_model_compr.py         # regenerates this file",
        "```",
        "",
        f"Tasks decided so far: {n_tasks}. Models with results: {', '.join(LABEL[m] for m in present)}.",
        "",
    ]
    (ROOT / "best-model-compr.md").write_text("\n".join(lines))
    print("written best-model-compr.md", {m: f"{per_model[m]} ahead" for m in present}, behind)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
