# Pre-registered decision rule: per-window probes (frozen checkpoints)

**Written:** 2026-10-16, before any label in this document has been computed and
before any checkpoint has been probed on these tasks.
**Fixed:** at the commit that adds this file. Nothing below changes after a
number it would affect has been seen.

This document does not amend `docs/preregistration.md`. That rule is closed and
returned a controlled negative (`results/decision_claims_val.json`). Nothing here
reinterprets it. `docs/preregistration_v3.md` (SIS) is a separate, unapproved draft.

## 1. Motivation (stated before any result)

In the Hi-C-free setting the model keeps only local edges (radius 3) over 4
blocks, so a window can draw information from at most about ±12 windows
(about ±60 kb). The pre-registered contact task scores pairs at ≥150 kb, and
the two windows of such a pair never exchange information. The contact score can
therefore only reflect per-window features, and it measures them indirectly.

This study asks the per-window question directly: **does Hi-C-conditioned
pretraining change what a single window's Hi-C-free representation encodes about
3D genome organisation?**

No model, loss, config or checkpoint changes. Only evaluation runs.

## 2. Labels (GM12878, `4DNFIXP4QG5B.mcool`, ICE-balanced)

All labels are per 5 kb bin, computed by `scripts/window_labels.py` from the mcool
already on disk. Only bins that are usable (`bins.npz["usable"]`) and have a
finite label are scored.

| Task | Label | Type |
|---|---|---|
| T1 insulation | Diamond insulation score at 5 kb, square of 20 bins (100 kb). log2 of the score over the chromosome's mean score. | regression |
| T2 compartment | First eigenvector of the cis O/E Pearson-correlation matrix at 100 kb, oriented so that it correlates positively with GC content. Each 5 kb bin takes the value of its 100 kb bin. | regression |
| T3 boundary | A bin is a boundary if its insulation (T1) is a local minimum within ±5 bins and its boundary strength (mean of the maxima within 5 bins on each side, minus the value) is ≥ 0.1. A bin is labelled positive if it lies within ±1 bin of a boundary. | binary |

## 3. Representation and probe

- **Representation:** `z` from the Hi-C-free forward pass (`use_structure=False`,
  no masking), the same setting as the pre-registered study. Samples of 128
  windows with stride 128, so each window appears once.
- **Probe:** a linear model on standardized `z` (mean and SD from train
  chromosomes).
  - T1 and T2: ridge regression, α = 1.0.
  - T3: L2-logistic regression, C = 1.0, class-balanced weights.
- **Training:** fitted on the 17 training chromosomes and scored on validation
  (chr10, chr11). The test chromosomes stay sealed.
- **Metrics:**
  - T1 and T2: Pearson r.
  - T3: AUPRC.

## 4. Arms and seeds

- **Confirmatory:** Full, B3, B0 and B1, seeds 1–3, the existing checkpoints.
- **Secondary, reported whatever the outcome:** seed 0 of every arm, including
  B2, B4 and B5.
- **Reference baselines, reported whatever the outcome:**
  - per-window GC fraction and N fraction (2 features);
  - the randomly initialised model (Full architecture, seed 1, no training).

## 5. Decision rule

The statistic is unchanged from `docs/preregistration.md`. It is a paired
bootstrap over validation **samples** (128-window blocks), with 10,000
resamples, bootstrap seed 20261008, on the metric averaged over seeds 1–3.

Three tasks are tested, so each CI is a Bonferroni-corrected **98.33%** CI.
"X beats Y on task T" requires:
- the CI lower bound > 0, and
- X > Y in at least 2 of the 3 seeds.

**Claim W (Hi-C pretraining improves per-window 3D features).** Claim W holds
on task T if Full beats B0 **and** Full beats B1 on T. Claim W passes if it
holds on at least one task, and the tasks where it holds are named.

**Claim W′ (the gain needs real strengths).** On each task where Claim W
holds, Full is tested against B3. This is reported, not required.

## 6. Pre-specified wording

| Outcome | Statement |
|---|---|
| W holds on ≥ 1 task | "Hi-C-conditioned pretraining improved the Hi-C-free per-window representation of [tasks], over both a DNA-only and a random-graph control, although it did not improve long-range contact prediction." |
| W holds on no task | "Hi-C-conditioned pretraining did not improve per-window 3D features either; together with the contact result, the Hi-C-free representation is not measurably changed by Hi-C conditioning at this scale." |

The claim may not be strengthened beyond this wording. No task, label
definition, probe or hyper-parameter is changed after a result is seen. If a
label computation fails, it is fixed and the fix is disclosed. No other task is
substituted.

## 7. Test split

Opened once, after Section 6 is decided on validation, for the seeds 1–3 arms
in Claim W, with the same probes refitted the same way.

---

## Amendment 1: extended task suite (2026-10-26, before any new label is computed)

**What had been seen when this amendment was written:** the T1–T3 labels and one baseline, the GC/N-fraction baseline on validation (T1 insulation r = 0.102, T2 compartment r = 0.467, T3 boundary AUPRC = 0.065; `results/window_probes/baseline_gc.json`). No checkpoint of any arm had been probed on any task.

### A1.1 Added tasks (GM12878, ENCODE, GRCh38, per 5 kb window)

| Task | Label | Type | Metric |
|---|---|---|---|
| T4 H3K27ac | Window overlaps ≥1 replicated/IDR peak | binary | AUPRC |
| T5 H3K4me3 | Same | binary | AUPRC |
| T6 H3K27me3 | Same | binary | AUPRC |
| T7 CTCF | Same | binary | AUPRC |
| T8 open chromatin | Window overlaps ≥1 DNase-seq peak | binary | AUPRC |
| T9 expression | log(1 + TPM) of the highest-TPM gene whose TSS (GENCODE, ENCODE RNA-seq gene quantification) lies in the window; scored only on windows containing a TSS | regression | Pearson r |

- The exact ENCODE accessions are recorded in `results/window_probes/label_sources.json` when the labels are built. For each target, the file is the released GRCh38 file marked as preferred default, or otherwise the first in the ENCODE search order.
- The probes are those of Section 3: ridge regression (α = 1) for T9, and class-balanced L2-logistic regression (C = 1) for T4–T8.

### A1.2 Decision rule

The rule is unchanged from Section 5 except for the correction. **Nine tasks are now tested, so each CI is a Bonferroni-corrected 99.44% CI.** This also applies to T1–T3, which makes the original rule stricter, not looser.

Claim W is reported per task, and every task is reported whatever the outcome.

### A1.3 Settings

Two settings are run for every arm, seeds 1–3, and both baselines (GC/N, random-init):
- **Primary:** the Hi-C-free setting of Section 3.
- **Secondary:** the sequence-only setting, with local-edge strengths set to 0.5. This was found after the original document was written; it is the honest "DNA only" condition.

### A1.4 Test split

The test split is opened once for every task, after the validation decision. It is reported as measured.

### A1.5 External baseline (secondary)

One public DNA language model (HyenaDNA, a small checkpoint) is run through the same probes, with its embeddings mean-pooled to 5 kb. It is reported as a reference, not as a claim.

### A1.6 File choice (2026-10-26, before any ENCODE label is built)

Several files are marked preferred default for some targets. Rule: take the first released file whose output type is replicated or IDR-thresholded peaks (any "peaks" for DNase-seq), in ENCODE search order. For expression, take the first polyA-plus RNA-seq gene quantification: polyA-minus libraries measure non-polyadenylated RNA and do not represent gene expression.

| Task | Accession | Output type |
|---|---|---|
| T4 H3K27ac | ENCFF367KIF | replicated peaks |
| T5 H3K4me3 | ENCFF188SZS | replicated peaks |
| T6 H3K27me3 | ENCFF695ETB | replicated peaks |
| T7 CTCF | ENCFF797SDL | IDR thresholded peaks |
| T8 DNase | ENCFF759OLD | peaks |
| T9 expression | ENCFF395EXV | gene quantifications (GENCODE V29) |

- TSS positions come from GENCODE release 29 (the annotation of the quantification): the gene-level `start` for `+` strand genes and the gene-level `end` for `-` strand genes.

---

## Amendment 2: external models and a second cell line (2026-10-27, before any number below is computed)

**What had been seen when this amendment was written:** every GM12878 result in Amendment 1, including the validation decisions in both settings and the test decision for the first six tasks. No external model had been embedded, and no K562 label had been built.

### A2.1 External DNA language models (reference comparison)

- **Models:**
  - HyenaDNA-small (`LongSafari/hyenadna-small-32k-seqlen-hf`);
  - Nucleotide Transformer v2-50M (`InstaDeepAI/nucleotide-transformer-v2-50m-multi-species`).
- **Representation:** each 5 kb window is embedded on its own, using the mean of the last hidden layer over its tokens.
- **Probes, windows, splits, metrics and bootstrap:** identical to Sections 3–5 and Amendment 1, for all nine tasks.
- **Comparisons:** ChromGraphFM (full, seeds 1–3) against each external model, with a 99.44% interval per task.
  - The external models are deterministic, so the "2 of 3 seeds" condition is replaced by "full > model in at least 2 of the 3 seeds".
  - Every task is reported whatever the outcome. This comparison is a reference, not a claim of superiority.

### A2.2 Second cell line (K562), transfer of frozen representations

- **Labels:** from the 4DN K562 processed files listed in `data/manifest.json` (insulation 4DNFIXU7QLG6, compartments 4DNFIWUAO2QI, boundaries 4DNFI4EFYN3Q). Each label is averaged over each 5 kb bin. For boundaries, the label is a call within ±1 bin.
- **Representations:** the frozen GM12878-pretrained models are used unchanged, in the Hi-C-free setting.
- **Probes:** refitted on K562 labels on the training chromosomes.
- **Decision rule:** that of Section 5, applied to three tasks with a Bonferroni 98.33% CI.
- **Reporting:** decided on validation and confirmed on test, reported as a transfer test. No K562 Hi-C enters the model.


-

---

## Amendment 3: labels from independent assays (2026-10-27, before any such label is built)

**Motivation:** the blind review (paper/BLIND_REVIEW_REPORT.md) found that the T1–T3 labels share their source with the pretraining Hi-C.

**Tasks (GM12878, 4DN, GRCh38, per 5 kb window):**

| Task | Label | Type | Metric |
|---|---|---|---|
| I1 replication timing | Mean of 2-stage Repli-seq normalized counts (4DNFIIMJQ8NT) over the window | regression | Pearson r |
| I2 ChIA-PET loop anchor | The window contains an anchor of at least one in situ ChIA-PET long-range interaction (4DNFI9SL1WSF) spanning at least 25 kb | binary | AUPRC |

**Method:** the probes, settings, arms, seeds and baselines are those of Amendment 1. The decision rule is that of Section 5, with a Bonferroni 97.5% CI over two tasks. Validation decides; test is read once. Results are reported whatever the outcome.

**Fix to I2 (made before any model was probed on it):** the ChIA-PET file is mostly single-PET contacts. With every contact counted, 67–79% of windows were labelled as anchors, which leaves the label nearly uninformative. Following the usual practice of calling interactions from PET clusters, an interaction now needs a PET count of at least 2 (column 7) as well as a span of at least 25 kb.
