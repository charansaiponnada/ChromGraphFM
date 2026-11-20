# Pre-registered decision rule, v3: self-inferred structure (SIS)

**Written:** 2026-10-16, after the v1 confirmatory sweep was decided and before
any SIS arm has been trained or evaluated on real data.
**Status:** draft, pending approval. Fixed on the day the first SIS run starts.
Nothing here may change after a number it would affect has been seen.

This document does not amend `docs/preregistration.md`. That rule is closed:
its confirmatory sweep returned a controlled negative
(`results/decision_claims_val.json`), and no v3 result may be used to reinterpret it.

---

## 1. What has been seen, and what motivates this

All numbers below were produced on this machine and are cited to their files.

### 1.1 The v1 confirmatory result (closed)

`results/decision_claims_val.json`, from `scripts/decide.py claims --recipe v1`,
406 paired windows, 10,000 bootstrap resamples, seed 20261008:

| comparison | diff | 95% CI | seeds ahead |
|---|---|---|---|
| A: Full > B3 (head) | +0.0008 | [-0.0060, +0.0078] | 1/3 |
| B: Full > B0 (probe) | +0.0154 | [-0.0040, +0.0348] | 3/3 |
| B: Full > B1 (probe) | +0.0098 | [-0.0075, +0.0264] | 2/3 |
| B: B3 > B0 (probe) | +0.0080 | [-0.0092, +0.0255] | 2/3 |
| B: B3 > B1 (probe) | +0.0024 | [-0.0154, +0.0195] | 1/3 |

Claim A false, Claim B false. Headline: no positive claim.

### 1.2 The gap that motivates v3

Long-range Pearson on val, mean over seeds 1-3, from `results/*/metrics.json`:

| arm | head, Hi-C-free | head, with Hi-C | probe, Hi-C-free |
|---|---|---|---|
| full | +0.1993 | **+0.6442** | +0.1754 |
| b3_shuffled_hic | +0.1984 | +0.5971 | +0.1680 |
| b0_dna_only | -0.0097 | n/a | +0.1600 |
| b1_random_graph | +0.1528 | +0.1755 | +0.1656 |

Two facts follow, and they are the whole case for v3:

1. **Measured contacts are richly informative to this architecture.** Full with
   Hi-C reaches 0.644 against B1's random graph at 0.176. Full also beats B3 by
   +0.045 with Hi-C present, so contact *strength*, not only topology, is used.
2. **None of it survives removing Hi-C at inference.** Every arm collapses into
   the same 0.16-0.20 band, including B0, which never saw a contact graph.

### 1.3 Why this is not fixable by a loss weight

The obvious remedy -- distil the Hi-C-conditioned representation into the
Hi-C-free one -- has already been run and rejected. `configs/v2.yaml` is
`base.yaml` + `contact_target: log_oe` + `lambda_distill: 1.0`
(`chromgraph/train.py:207-219`, `distill_loss`). At seed 0:

| run | head, Hi-C-free | head, with Hi-C | probe |
|---|---|---|---|
| full_seed0 (v1) | +0.2066 | 0.669 | +0.1612 |
| full_v2_seed0 | +0.1653 | 0.758 | +0.1745 |
| b3_shuffled_hic_seed0 (v1) | +0.1848 | 0.533 | +0.1925 |
| b3_shuffled_hic_v2_seed0 | +0.1839 | 0.708 | +0.1999 |

Distillation improved the conditioned pass and *degraded* the Hi-C-free head.
Section 2 of `docs/preregistration.md` chose v1 on exactly this evidence.

The reason is structural, not numerical. In `chromgraph/model.py:338-374`, a
Hi-C-free pass calls `_edges(..., use_structure=False)`: the distal edges are
not weakened, they are **absent**. The structure-conditioned blocks run with a
local-only graph. Distillation therefore asks a pathway that has no structural
input to reproduce the output of one that does. The deficit is in what the
free pass can represent, not in how hard it is pushed.

## 2. The architecture

**SIS (self-inferred structure): the model predicts its own contact graph from
sequence and attends over the predicted graph whenever measured Hi-C is absent.**

Concretely, added to the existing encoder and blocks:

- **Graph predictor.** From the node encodings `h` (sequence only, no Hi-C), a
  bilinear scorer produces a contact score for every candidate node pair within
  the model's 128-node window. Candidate pairs are the same ones the measured
  graph is built from, so the predicted and measured graphs are directly
  comparable objects.
- **Predicted graph construction.** Top-k selection with the same `top_k_edges`
  and `min_separation` as the measured graph, plus the same local radius. The
  predicted strengths feed `edge_bias` exactly as measured strengths do, so the
  blocks are unchanged and the two graphs are interchangeable at the interface.
- **Supervision.** The predictor is trained against the measured graph with the
  same `log_oe` target the contact head uses. Held-out edges
  (`held_out_edge_frac: 0.15`) stay held out from the predictor's input and are
  used only as targets, exactly as now.
- **Routing.** With measured Hi-C present, the blocks use it. With Hi-C absent,
  the blocks use the predicted graph instead of an empty one. Training sees both
  routes via the existing `structure_dropout`, so neither is out of distribution.

The contribution claimed is **structure internalization**: a sequence-only model
that reconstructs the conditioning signal it was trained with, rather than
degrading to a sequence-only model when that signal is withdrawn. The headroom
it targets is measured, not assumed: 0.644 with Hi-C against 0.199 without.

## 3. Confirmatory runs

- **Arms:** `sis` (new), and as baselines the already-trained `full`,
  `b3_shuffled_hic`, `b0_dna_only`, `b1_random_graph` from the v1 sweep.
- **Control arm, required:** `sis_shuffled_target` -- identical in every way,
  but the graph predictor is supervised against the *shuffled* strengths B3
  uses. If SIS beats this, the gain comes from predicting real contacts and not
  from the extra parameters, the extra loss term, or the denser graph.
- **Seeds:** 1, 2, 3 for `sis` and `sis_shuffled_target`, 20,000 steps, recipe
  v1 in every other respect, so the comparison against the existing baselines is
  matched. No baseline is retrained.
- **Setting, metric, statistic:** unchanged from `docs/preregistration.md`
  Section 3 -- `hic_free` on chr10/chr11, long-range (>= 150 kb) Pearson r,
  paired-window bootstrap, 10,000 resamples, seed 20261008, "X beats Y" requires
  CI lower bound > 0 and X > Y in >= 2 of 3 seeds.

## 4. The claims

**Claim C, internalization (the headline):** SIS beats Full on the head metric,
Hi-C-free.

**Claim D, the gain is from real structure:** SIS beats `sis_shuffled_target` on
the head metric, Hi-C-free.

**Claim E, it is not merely a better sequence model:** SIS beats B0 and beats B1
on the probe metric.

## 5. What the paper claims

| C | D | E | Headline |
|---|---|---|---|
| pass | pass | pass | **A sequence-only model can internalize measured 3D contacts by predicting its own contact graph, recovering accuracy that Hi-C-conditioned pretraining does not transfer.** |
| pass | fail | any | No internalization claim. The gain is reported as a capacity or regularization effect, with the shuffled-target control as the evidence. |
| fail | any | pass | SIS is reported as not closing the Hi-C-free gap, with the v1 negative, and Claim E reported as a secondary representation-quality finding. |
| fail | any | fail | **Second controlled negative:** the Hi-C-free gap is not closed by self-inferred structure either. Reported with Section 1.2 as the measured size of what remains unexplained. |

Wording is fixed in substance. The claim may not be strengthened.

## 6. Secondary, reported whatever the outcome

- Graph-prediction quality itself: precision/recall of predicted edges against
  measured edges, and Pearson r of predicted against measured strength. This is
  reportable even if every claim above fails, and it bounds what any
  sequence-only method could achieve.
- SIS with measured Hi-C present, as an upper bound.
- Distance strata: short (< 50 kb) and medium (50-150 kb).
- Parameter count and GPU-hours against `full`, since SIS adds a head.

## 7. Test split

Still sealed. Opened once, after Section 5 is decided on val, for seeds 1-3 of
the arms in the chosen claim. The v1 seed-0 test numbers remain spent and
exploratory. Nothing is re-selected or retrained after test is opened.

## 8. Stopping

- One architecture, one pre-registration. If Claim C fails, the result is the
  fourth row of Section 5. No third recipe is screened to rescue it.
- A crashed run resumes from its checkpoint; it is never replaced by a different
  seed.
- The v1 sweep and its decision file are frozen. No v3 run may be used to
  reinterpret them.

## 9. Cost

At the measured 0.70 it/s (`logs/full_seed1.train.log`), a 20,000-step run is
~7.9 GPU-h. Six runs (2 arms x 3 seeds) is ~48 GPU-h, plus evaluation and
probing, on 2x L40S. The graph predictor adds parameters and a per-step cost
that has not been measured; the first run will establish it.
