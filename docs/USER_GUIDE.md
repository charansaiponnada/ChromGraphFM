# User guide

This guide gives the procedures to make the data, train the models, evaluate them and apply the decision rules.

Do the procedures in the given sequence. Run all commands from the top folder of the repository.

Each procedure tells you if it needs a GPU.

## 1. Install the software

You do not need a GPU for this procedure.

1. Make a Python environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. Install the package and its dependencies:

   ```bash
   pip install -e .
   ```

3. On a GPU computer, install the GPU dependencies also:

   ```bash
   pip install -r requirements-gpu.txt
   ```

4. Make sure that PyTorch can find the GPU:

   ```bash
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```

   The second value must be `True` on a GPU computer.

5. Record the properties of the computer:

   ```bash
   python scripts/probe_env.py
   ```

   This program writes the file `env_probe.json`. The file gives the Python version, the GPU, the GPU memory and the disk space.

`requirements-lock.txt` gives the exact package versions that the study used.

## 2. Run the tests

You do not need a GPU or data for this procedure.

1. Run all the tests:

   ```bash
   python tests/run_all.py
   ```

2. Make sure that all the tests pass.

The tests use small synthetic chromosomes. They show that the code is internally correct. They do not show that the model works on real data.

## 3. Make the data

You do not need a GPU for this procedure. It needs an internet connection and a large disk.

The data comes from public sources: the GM12878 Hi-C map from the 4D Nucleome Data Portal and the hg38 reference genome. `data/manifest.json` gives the accession and the checksum of each file.

1. For a small test dataset (one chromosome), run:

   ```bash
   python scripts/build_data.py --pilot
   ```

2. For the full dataset, run:

   ```bash
   python scripts/build_data.py --full
   ```

   The full dataset takes some hours to make.

3. Make sure that the contact graphs and the control graphs are correct:

   ```bash
   python scripts/build_graphs.py --chrom chr20 --all-arms
   ```

## 4. Train a model

You need a GPU for this procedure. One run takes approximately 7.4 hours on one NVIDIA L40S GPU.

The study has seven arms (model types):

| Arm | Hi-C signal during pretraining |
|---|---|
| `full` | Measured contacts control the attention |
| `b0_dna_only` | No contact graph (DNA only) |
| `b1_random_graph` | Random edges in place of the measured edges |
| `b2_distance_only` | Measured edges, all with the same strength |
| `b3_shuffled_hic` | Measured edges, with the strengths mixed between edges |
| `b4_late_fusion` | Hi-C summaries added after the encoder |
| `b5_contrastive_only` | Hi-C used only as a training target |

1. To train one arm with one seed, run (for example, `full` with seed 1):

   ```bash
   python scripts/pretrain.py --arm full --seed 1
   ```

2. Do step 1 for each arm and seed that you need. The study used seeds 1, 2 and 3 for `full`, `b0_dna_only`, `b1_random_graph` and `b3_shuffled_hic`.

The training writes its files to `results/<arm>_seed<seed>/`.

CAUTION: Use only `configs/base.yaml` to repeat the study. The file `configs/v2.yaml` is a screened variant that was not selected.

## 5. Evaluate a model

You need a GPU for this procedure.

1. Evaluate contact prediction with the model's own contact head:

   ```bash
   python scripts/evaluate.py --run full_seed1
   ```

2. Evaluate contact prediction with a new probe on the frozen model:

   ```bash
   python scripts/probe.py --run full_seed1
   ```

3. Evaluate the model with DNA alone (the local edge strengths set to 0.5):

   ```bash
   python scripts/eval_neutral_local.py --run full_seed1
   ```

4. Do steps 1 to 3 for each trained model.

## 6. Apply the decision rule for contact prediction

You do not need a GPU for this procedure.

1. Apply the pre-registered rule on the validation chromosomes:

   ```bash
   python scripts/decide.py claims --recipe v1
   ```

2. Calculate the block-bootstrap sensitivity analysis:

   ```bash
   python scripts/sensitivity.py
   ```

3. Calculate the local-interpolation baseline:

   ```bash
   python scripts/interp_baseline.py
   ```

WARNING: Open the test chromosomes only one time, and only after the validation decision. To open them, add `--open-test` to the command in step 1.

## 7. Run the per-window benchmark

You need a GPU for this procedure.

1. Make the labels for the nine GM12878 tasks:

   ```bash
   python scripts/window_labels.py
   python scripts/encode_labels.py
   ```

2. Make the labels for the K562 tasks and the independent assays:

   ```bash
   python scripts/k562_labels.py
   python scripts/indep_labels.py
   ```

3. Fit the linear probes for a model:

   ```bash
   python scripts/window_probe.py fit --run full_seed1
   ```

4. Fit the reference baselines:

   ```bash
   python scripts/window_probe.py fit --baseline gc
   python scripts/window_probe.py fit --baseline random
   ```

5. Apply the pre-registered rule:

   ```bash
   python scripts/window_probe.py decide
   ```

To use DNA alone, add `--neutral-local` to the commands in steps 3 and 5.

## 8. Compare with public models

You need two GPUs for this procedure.

The comparison uses the published weights of Evo2HiC and Caduceus. All models get the same settings: the same samples, DNA input only, the same probes and the same decision rule.

1. Start the full comparison:

   ```bash
   bash scripts/run_external_compare.sh
   ```

   The program starts a `tmux` session with the name `xcmp`.

2. To see the progress, run:

   ```bash
   tmux attach -t xcmp
   ```

3. If the program stops, run the command in step 1 again. The program continues from the last completed step.

4. After the validation decisions, open the test chromosomes for Evo2HiC:

   ```bash
   bash scripts/run_evo2hic_test.sh
   ```

NOTE: Caduceus needs a separate Python environment in `~/.venvs/caduceus`. The file `scripts/embed_caduceus.py` gives the necessary package versions.

## 9. Find a number from the manuscript

1. Find the manuscript section in the table "Main result files" in `README.md`.
2. Open the result file that the table gives.
3. In a decision file, read these values for each comparison:
   - `diff`: the difference between the two models
   - `ci`: the confidence interval
   - `seeds_ahead`: the number of seeds in which the first model is better
   - `pass`: `true` if the comparison passes the pre-registered rule
