# Archive this repository on Zenodo

This file gives the procedure to archive the code, the result files and the trained checkpoints on Zenodo. Zenodo gives the archive a permanent DOI. The manuscript's Data availability statement must give that DOI.

## What goes into the archive

| Part | Where it is | Size |
|---|---|---|
| Code, configurations, tests, data manifest, result files, decision rules | This repository | Approximately 13 MB |
| The 21 trained checkpoints (`checkpoint.pt`) | The GPU server, in `results/<run>/` | Approximately 90 MB each (model weights and optimiser state); approximately 2 GB for all 21 |

The checkpoints are not in git. You must take them from the GPU server.

The 21 runs are:

- 19 reported runs: `full_seed0` to `full_seed3`, `b0_dna_only_seed0` to `b0_dna_only_seed3`, `b1_random_graph_seed0` to `b1_random_graph_seed3`, `b3_shuffled_hic_seed0` to `b3_shuffled_hic_seed3`, `b2_distance_only_seed0`, `b4_late_fusion_seed0` and `b5_contrastive_only_seed0`.
- 2 exploratory runs from the screened variant: `full_v2_seed0` and `b3_shuffled_hic_v2_seed0`.

## Before you start

You must decide two things:

1. **Licence.** This repository has no licence file at this time. Without a licence, other people can read the code but they cannot use it again. Choose a licence (for example MIT or Apache-2.0 for the code, and CC-BY-4.0 for the result files). Add a `LICENSE` file to the repository before you make the archive.
2. **ORCID iDs.** If the authors have ORCID iDs, have them ready. Zenodo links each author to an ORCID iD.

## Procedure 1: Make the archive files

You need the GPU server for step 2.

1. On your computer, make a ZIP file of the repository:

   ```bash
   git archive --format=zip --prefix=ChromGraphFM/ -o ChromGraphFM_code_v1.0.0.zip main
   ```

2. On the GPU server, go to the old project folder. Make a ZIP file of the checkpoints:

   ```bash
   zip ChromGraphFM_checkpoints_v1.0.0.zip results/*_seed*/checkpoint.pt
   ```

3. Make sure that the checkpoint ZIP file has 21 files:

   ```bash
   unzip -l ChromGraphFM_checkpoints_v1.0.0.zip | grep -c checkpoint.pt
   ```

   The result must be `21`.

4. Copy the checkpoint ZIP file to your computer.

## Procedure 2: Upload to Zenodo

1. Go to https://zenodo.org and log in.
2. Select **New upload**.
3. Add the two ZIP files from Procedure 1.
4. Fill in the form with the values in the table "Metadata" below.
5. Select **Reserve DOI** if you want the DOI before you publish. You can then put the DOI in the manuscript first.
6. Select **Publish**.

CAUTION: After you publish, you cannot change or remove the files. You can only make a new version. Check the files and the metadata before you select Publish.

## Metadata

| Zenodo field | Value |
|---|---|
| Resource type | Software |
| Title | ChromGraphFM: code, results and trained checkpoints for contact-biased attention pretraining of a DNA encoder |
| Creators | Ponnada, Charan Sai; Kothapalli, Divya; Goparaju, Karthik; Pedapudi, Sanath |
| Affiliation (all creators) | Department of Computer Science and Engineering, Siddhartha Academy of Higher Education (Deemed to be University), Vijayawada, India |
| Description | See "Description text" below |
| Version | 1.0.0 |
| Language | English |
| Keywords | 3D genome; Hi-C; DNA language model; self-supervised learning; graph attention; chromatin compartments |
| Licence | The licence that you chose (see "Before you start") |
| Related works | "Is supplement to" the manuscript. Add its DOI after the journal publishes it. Add the GitHub repository URL as "Is derived from" if the repository is public. |

### Description text

Copy this text into the Description field:

> This record contains the code, configuration files, result files, pre-registered decision rules and the 21 trained checkpoints of ChromGraphFM. ChromGraphFM is a DNA encoder (7.3 million parameters). During self-supervised pretraining, measured Hi-C contacts from GM12878 control the attention between 5 kb DNA windows. After pretraining, the encoder runs without Hi-C.
>
> The study compares ChromGraphFM with six matched control models over three training seeds, with a chromosome-level split and decision rules fixed before the results were calculated. The result files give every number in the manuscript.
>
> Files:
> - ChromGraphFM_code_v1.0.0.zip: the code, configurations, tests, data manifest, result files and decision rules. Read README.md and docs/USER_GUIDE.md first.
> - ChromGraphFM_checkpoints_v1.0.0.zip: the trained weights of the 21 pretraining runs (results/<run>/checkpoint.pt).
>
> The input data are public. data/manifest.json gives the accession and checksum of each file.

## Procedure 3: After you publish

1. Copy the DOI from the Zenodo record. It has the form `10.5281/zenodo.NNNNNNN`.
2. In the manuscript, change the Data availability statement. Put the DOI in place of the text about the repository.
3. In `README.md`, add the DOI to the "Citation" section.
4. Commit and push the change:

   ```bash
   git add README.md
   git commit -m "Add the Zenodo DOI"
   git push
   ```

NOTE: Zenodo can also make an archive automatically from a GitHub release. This only works when the GitHub repository is public, and it does not include the checkpoints. Procedures 1 and 2 include the checkpoints, so use them.
