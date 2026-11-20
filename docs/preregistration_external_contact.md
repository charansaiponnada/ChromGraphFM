# Pre-registered protocol: external DNA models on held-out contact prediction

**Written:** 2026-11-16, before any external model has been embedded or probed on
this task.
**Status:** draft until committed. Fixed at the commit that adds this file.
Nothing below changes after a number it would affect has been seen.

This document does not amend `docs/preregistration.md` or
`docs/preregistration_window_probes.md`. It adds a reference comparison and
reinterprets nothing.

**What had been seen when this was written:**
- ChromGraphFM's own numbers on this task in the same setting. These are the frozen
  probes in `results/neutral_local/` for every arm. For example, Full seeds 1–3
  reach long-range r = 0.193, 0.175 and 0.160 on validation.
- HyenaDNA and NT-v2 on the per-window probes (window-probe Amendment 2).
- No number for Caduceus or Evo2HiC on any task.

## 1. Question

Take the paper's headline task: long-range (≥ 150 kb) contact prediction from DNA
alone. On this task, how does ChromGraphFM's frozen representation compare with
two public pretrained DNA models?
- **Caduceus**: a bidirectional, reverse-complement-equivariant Mamba DNA
  language model, pretrained on sequence only.
- **Evo2HiC**: a compact encoder distilled from Evo 2 (7B) under Hi-C guidance.
  `paper/NOVELTY.md` names it the closest competitor.

## 2. Models and weights (real weights only; there is no random-init fallback)

| Row | Model | Weights | Width |
|---|---|---|---|
| Full (confirmatory) | ChromGraphFM, arm `full`, seeds 1–3 | `results/full_seed{1,2,3}/checkpoint.pt`; the sha256 is recorded per run | 256 |
| B0 (reference) | ChromGraphFM, arm `b0_dna_only`, seeds 1–3 | `results/b0_dna_only_seed{1,2,3}/checkpoint.pt` | 256 |
| Caduceus | `kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16`, revision `d89eeb85` | HuggingFace | 256 |
| Evo2HiC | Pretrained DNA encoder (`DNA_encoder.encoder`) | Zenodo 10.5281/zenodo.17917911, `evo2hic_checkpoints.tar.zst`, `pretrained_weights`; the sha256 is recorded | 128 |
| Distance | No representation; the probe sees separation only | — | — |

Caduceus needs the `mamba-ssm` CUDA kernels. These have no build for the main
environment (torch 2.14 / CUDA 13). It therefore runs in `~/.venvs/caduceus`:
torch 2.5.1+cu124, mamba-ssm 2.2.6.post3 and causal-conv1d 1.5.4, all official
prebuilt wheels. It runs in fp32 and with the authors' kernels.

## 3. Input and context

- **DNA only, for every model.** ChromGraphFM runs in the Hi-C-free setting, and
  every local-edge strength is set to the neutral 0.5. The measured local
  strengths are Hi-C too, and the external models get none.
- **The same 640 kb for every model.** Each sample is 128 windows of 5 kb
  (`ShardDataset`, stride 128). No model sees DNA outside its sample.
  - **ChromGraphFM:** as trained.
  - **Caduceus:** the sample is cut into chunks of 26 windows (130 kb, within its
    trained 131,072 bp) at a stride of 13. Each window takes its embedding from
    the chunk whose centre is nearest.
    - The embedding is the last hidden state, made reverse-complement invariant
      (the mean of the forward half and the channel-flipped RC half, as the authors
      do for downstream tasks), then averaged over the window's 5,000 bp.
  - **Evo2HiC:**
    - The encoder runs over the whole sample. It was pretrained at 2 kb, so it
      emits one vector per 2 kb, and each 5 kb window takes the overlap-weighted
      mean of those vectors.
    - The input is one-hot DNA with N set to zero, as in the authors' loader.

## 4. Probe (identical for every row)

- **Head and fitting:** `chromgraph/probe.py` exactly. A fresh `ContactHead`
  (hidden width 128, input 2·width + 1) is fitted with AdamW at lr 1e-3, for 20
  epochs with batch 4096 and seed 1234, on the log(O/E) target.
- **Feature scaling:** features are standardised per dimension, with mean and SD
  taken from the endpoints of the training pairs. Representations of different
  models live on different scales, and the head's product features are
  sensitive to scale.
- **Training data:** the 1,500 training samples (seed 1234) that
  `chromgraph.probe` uses, giving 311,135 held-out pairs.
- **Scoring data:** every validation sample (chr10, chr11), giving the same
  held-out pairs as the existing ChromGraphFM probe (84,261 pairs, of which
  59,488 are long-range).
- **Plumbing check, run before any decision:** with standardisation off, the
  harness must reproduce `results/neutral_local/full_seed1` (long r 0.1933) to
  within 0.005. If it does not, nothing is decided until the cause is found.

## 5. Decision rule

- **Metric:** probe long-range Pearson r on validation.
- **Statistic:** that of `docs/preregistration.md` (`scripts/decide.py`). It is
  a paired bootstrap over validation samples, with 10,000 resamples and seed
  20261008. Full is averaged over seeds 1–3. The external models are
  deterministic, so each enters once per seed.
- **Correction:** two comparisons (Full vs Caduceus, Full vs Evo2HiC), so each
  CI is a **Bonferroni 97.5% CI**.
- **Outcome, per comparison:**
  - **Full ahead:** the CI lower bound > 0 and Full > model in ≥ 2 of 3 seeds.
  - **Full behind:** the CI upper bound < 0 and Full > model in ≤ 1 of 3 seeds.
  - **Otherwise:** no detectable difference.

## 6. Pre-specified wording

| Outcome | Statement |
|---|---|
| ahead | "On held-out long-range contacts from DNA alone, ChromGraphFM's frozen representation outperformed [model] under an identical probe." |
| no difference | "ChromGraphFM's frozen representation was not distinguishable from [model] on held-out long-range contacts from DNA alone." |
| behind | "[model]'s frozen representation outperformed ChromGraphFM on held-out long-range contacts from DNA alone." |

These are reference comparisons. They are not the paper's primary claim.

## 7. Reported whatever the outcome

- Every row of Section 2. Each is reported on all three separation strata and
  overall, with Pearson r, Spearman, MSE and AUPRC.
- Full vs B0: same architecture, without Hi-C. It is reported, not decided.
- **Sensitivity, per chromosome:**
  - Evo2HiC's pretraining used Hi-C from other biosamples on **chr11**. Its
    training chromosomes are all except 8, 9 and 10.
  - **chr10** is in Evo2HiC's test set. GM12878 is one of its held-out test
    biosamples.
  - Caduceus pretrained on hg38 sequence, which includes both chromosomes but no
    Hi-C.
  - ChromGraphFM never saw chr10 or chr11.
- **Deviations from the authors' setups:**
  - Evo2HiC's mappability track is set to 1, because no Umap track is on disk.
  - Caduceus is run in 130 kb chunks inside the 640 kb sample.
  - Parameter counts are not matched; each model is used as released. The counts
    are recorded.

## 8. Test split

The test split is opened once, after the validation decision. It is opened for
the same rows and with the same probes refitted the same way
(`scripts/compare_models.py run --split test --open-test`). It is reported as
measured.

## 9. Downstream tasks and the "best" table

**What had been seen when this section was written:**
- Every per-model validation metric in `results/window_probes/`. This includes
  HyenaDNA and NT-v2 (window alone and context-matched) and ChromGraphFM in both
  settings.
- The paired decisions of Full against HyenaDNA and NT-v2. These were run with
  ChromGraphFM in the Hi-C-free setting, which keeps the measured local strengths.
- No DNA-only (`--neutral-local`) paired decision against any external model.
- No number for Caduceus or Evo2HiC.

**Tasks:** every per-window task the repository has, with labels, probes and
splits unchanged (`docs/preregistration_window_probes.md`):
- T1–T9 for GM12878;
- the three K562 transfer tasks (Amendment 2);
- the two independent assays (Amendment 3).

**Representations:**
- Caduceus and Evo2HiC per-window embeddings are those of Section 3. They are
  computed once for every train, val and test sample and read by
  `scripts/window_probe.py` from the cache.
- ChromGraphFM enters in the DNA-only setting (`_neutral` files). The earlier Full
  vs HyenaDNA/NT decisions used measured local strengths. In this table they are
  re-run in the DNA-only setting, so that every row sees DNA only.

**Rule per comparison:** unchanged from the window-probe document. It is the
paired sample bootstrap, with a Bonferroni CI over the tasks of the family
(99.44% for the nine GM12878 tasks, 98.33% for K562, 97.5% for the independent
assays), and requires Full > model in ≥ 2 of 3 seeds. For the contact task it is
Section 5 above.

**"Best on task T":** Full beats **every** external model that has a result on T.
- The external models are Caduceus, Evo2HiC, HyenaDNA, HyenaDNA-ctx, NT-v2 and
  NT-v2-ctx. For the contact task and the independent assays they are Caduceus
  and Evo2HiC only, because HyenaDNA and NT-v2 were never fitted there.
- Requiring every comparison to pass is an intersection–union test, so no further
  correction is applied.
- A missing comparison makes T "incomplete", never "best".

The wording for each task where the rule holds is: "ChromGraphFM's DNA-only
representation was the best of the [k] DNA models tested on [T]". Every task is
reported whatever the outcome, including those where an external model is ahead.
The test split is read once, after all validation decisions.

## Note: order in which the test split is opened (2026-11-16, ~11:50 IST)

At the user's request, the test split was opened first for the **Evo2HiC comparisons only**. This was
after every Evo2HiC validation decision was final and committed (commit `cb18287`). It covers:
- the contact task;
- the GM12878 tasks;
- the K562 tasks;
- the independent assays.

The Caduceus, HyenaDNA and NT-v2 comparisons are opened later, once each, after their own validation
decisions. Nothing in Sections 1–9 changes: the same probes and the same rule are used.
