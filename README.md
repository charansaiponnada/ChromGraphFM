# ChromGraphFM

ChromGraphFM is a DNA encoder. It makes one vector for each 5 kb window of DNA.

During pretraining, measured Hi-C contacts control the attention between windows. After pretraining, the encoder runs without Hi-C.

This repository contains the code, the configuration files, the result files and the pre-registered decision rules for the study. The study is described in a manuscript that is submitted to the journal *Computational Biology and Chemistry*.

## The question that the study tests

The study tests one question: do measured Hi-C contacts that are used only during pretraining make a better DNA encoder?

To answer the question, the study compares ChromGraphFM with six control models. Each control model removes one part of the Hi-C signal. All models have the same architecture, the same data and the same number of training steps.

The decision rules were written before the results were calculated. The rules are in the `docs/` folder.

## Contents

| Folder or file | Contents |
|---|---|
| `chromgraph/` | The model, the contact graph, the data loader, the training code and the evaluation code |
| `configs/` | `base.yaml` is the configuration for all confirmatory runs. `v2.yaml` is a screened variant that was not selected. |
| `scripts/` | The command-line programs: data, training, evaluation, probes, decisions and model comparisons |
| `tests/` | The tests. They do not need a GPU or data. |
| `data/` | `manifest.json` gives the accession and the checksum of each input file. The other files are quality reports. |
| `results/` | The metrics, the run settings and the decision files for each trained model |
| `docs/` | The pre-registered decision rules and a numerical check of the mathematics |
| `docs/USER_GUIDE.md` | The step-by-step procedures |
| `ZENODO.md` | The procedure to archive the code, the results and the checkpoints on Zenodo |

The trained model weights (checkpoints) are not in this repository. They are too large for git.

## Requirements

- Python 3.10 or a later version. Python 3.11 is recommended.
- PyTorch 2.6 or a later version.
- One NVIDIA GPU for training. The study used one NVIDIA L40S GPU for each run.
- Approximately 7.4 hours of GPU time for each training run.
- No GPU for the tests.

## Quick start

1. Get the code:

   ```bash
   git clone https://github.com/charansaiponnada/ChromGraphFM.git
   cd ChromGraphFM
   ```

2. Make a Python environment and install the package:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -e .
   ```

   On Windows, use `.venv\Scripts\activate` to start the environment.

3. Run the tests:

   ```bash
   python tests/run_all.py
   ```

4. Go to `docs/USER_GUIDE.md` for the full procedures: data, training, evaluation and decisions.

## Main result files

The numbers in the manuscript come from these files.

| Manuscript section | Result files |
|---|---|
| With Hi-C supplied | `results/<run>/metrics.json`, `results/sensitivity.json`, `results/interp_baseline.json` |
| Primary endpoint (contacts without Hi-C) | `results/<run>/probe_metrics.json`, `results/decision_claims_val.json`, `results/decision_claims_test.json` |
| Contacts from DNA alone | `results/decision_claims_val_neutral_local.json`, `results/neutral_local/` |
| Per-window benchmark | `results/window_probes/<model>.json`, `results/window_probes/decision_window_probes*.json`, `results/review_analyses.json` |
| Independent assays and K562 | `results/window_probes/decision_window_probes_indep*.json`, `results/window_probes/decision_window_probes_k562*.json` |
| Public DNA language models | `results/window_probes/decision_window_probes_test_vs_*.json` |
| Comparison with Evo2HiC | `results/external_compare/decision_val_evo2hic.json`, `results/external_compare/decision_test_evo2hic.json`, `results/window_probes/decision_window_probes_neutral*_vs_evo2hic.json` |

In these names, `<run>` is a model and a seed, for example `full_seed1`.

## Pre-registered decision rules

| File | Contents |
|---|---|
| `docs/preregistration.md` | The main decision rule for contact prediction |
| `docs/preregistration_window_probes.md` | The rule for the nine per-window tasks, the independent assays and K562 |
| `docs/preregistration_external_contact.md` | The rule for the comparison with public models (Evo2HiC and Caduceus) |
| `docs/preregistration_v3.md` | A later protocol version |

The validation chromosomes make each decision. The test chromosomes are read one time, after the decision.

## Citation

If you use this code, cite the manuscript:

> C.S. Ponnada, D. Kothapalli, K. Goparaju, S. Pedapudi. ChromGraphFM: contact-biased attention pretraining improves Hi-C-free DNA representations of insulation and A/B compartments. Manuscript submitted to *Computational Biology and Chemistry*, 2026.

## Contact

Charan Sai Ponnada, Department of Computer Science and Engineering, Siddhartha Academy of Higher Education (Deemed to be University), Vijayawada, India.
