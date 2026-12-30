# MechSyn

MechSyn: Mechanism-Constrained Evidence Chains for Anticancer Drug Synergy Prediction and Verifiable Pathway Explanation

![MechSyn architecture and native path ranking](figures/Fig1.png)

The implementation of MechSyn.

MechSyn is a dual-branch deep learning framework for continuous anticancer drug synergy prediction and pathway-level explanation. It couples a context-conditioned multi-view interaction backbone (CMIB) with a mixture-of-experts evidence-chain decoder (MExD) over structured pharmacological paths derived from a biomedical knowledge graph.

Download the companion data archive ([MechSyn_data.zip](https://drive.google.com/uc?export=download&id=17Ni_axBHSk2ZYGGVO4XenesbpGSIU16a)) for study partition indices, open-license reference tables, data sources, and input schemas. Extract MechSyn_data/ next to run.py and review MechSyn_data/README.md before running training.

## Release Scope

This repository provides the complete source code for MechSyn, including input preprocessing (prepare.py), study-partition restoration (restore_splits.py), model definitions (mechsyn/), two-stage training, and five-fold cross-validation evaluation (run.py). Raw screening datasets, third-party licensed resources, and trained checkpoints are not bundled in the source archive. The companion data archive (MechSyn_data.zip) provides the processed NCI-ALMANAC response table, five-fold partition indices for both datasets, and open-license knowledge-graph reference tables. Additional third-party inputs—including DrugCombDB responses, molecular features, basal cell-line expression matrices, and DrugBank-derived paths—are prepared locally following MechSyn_data/README.md. Because locally prepared molecular features or custom annotations may vary across environments, reproduced metrics may exhibit minor numerical differences from the benchmark runs reported in the manuscript.

## Setup

Use a clean Python 3.9 environment. The pinned versions in requirements.txt target CPU execution; for GPU training, install a PyTorch build matching your local CUDA toolkit.

    python -m pip install -r requirements.txt
    python prepare.py --help
    python run.py --help

## Prepare Inputs

Run all commands from the directory containing run.py. Follow MechSyn_data/raw_data/README.md to prepare raw/drugs.csv, raw/vectors.npz, and raw/cells.csv, and supply inputs/mapping.csv and inputs/paths.jsonl as specified in MechSyn_data/processed/README.md. Use consistent drug identifiers throughout.

    python prepare.py drugs raw/drugs.csv
    python prepare.py cells raw/cells.csv

To restore the study five-fold partitions, run the commands below (the second command requires a matching local raw/drugcombdb.csv; each dataset can be restored independently):

    python restore_splits.py almanac
    python restore_splits.py drugcombdb

Alternatively, generate fresh five-fold partitions from local response tables (use only one partition method per dataset directory):

    python prepare.py drugcombdb raw/drugcombdb.csv
    python prepare.py almanac MechSyn_data/processed/almanac.csv

The prepare.py dataset commands create five-fold cross-validation partitions under inputs/splits/. Random splits (STD) partition individual records, whereas leave-cell-line-out splits (SC) partition distinct cell lines so that test cell lines never appear in the corresponding training or validation sets. In both schemes, 20% of non-test records are reserved for validation (outer seed 42; validation seed 42 + fold_index, zero-based). prepare.py does not overwrite existing split directories; custom partitions may be supplied directly under inputs/splits/{dataset}_{split}_{fold}/ as train.csv, val.csv, and test.csv using the same schema.

## Train and Evaluate

Start with a single fold and use a fresh output directory for each independent run:

    python run.py train --task drugcombdb_STD_0 --output trial
    python run.py evaluate --task drugcombdb_STD_0 --output trial

To run all four benchmark scenarios across five folds, omit --task (add --device cuda for GPU training):

    python run.py train --output experiment --device cuda
    python run.py evaluate --output experiment --device cuda

### Training Schedule

Training proceeds in two stages per fold, selecting the checkpoint with the lowest validation RMSE in each stage:

1. Stage 1 (CMIB pretraining): Trains the drug–cell interaction backbone for up to 20 epochs.
2. Stage 2 (Joint training): Initializes from the best Stage 1 backbone checkpoint and jointly optimizes CMIB and MExD with additive branch fusion for up to 80 epochs.

Optimizer and scheduler settings are configured in config.yaml. The train command automatically runs evaluation on the best joint checkpoint; evaluate reloads train/{task}/joint/best.ckpt under the specified output directory.

### Evaluation Protocol

Each task writes per-sample predictions to test.csv; full runs additionally write metrics.csv and summary.csv reporting five-fold equal-weight means and sample standard deviations of RMSE and R².

Random five-fold cross-validation (STD): Evaluates direct model predictions f on each test sample.

Leave-cell-line-out cross-validation (SC): Applies validation-tuned distribution-shift calibration to mitigate unseen-cell transcriptional shift. During validation and test inference, each held-out cell line is represented by the mean expression vector across distinct training-fold cell lines to obtain model output f. Let b denote the training-fold mean synergy score of the unordered drug pair (falling back to the overall training-fold mean for unseen pairs). A single shrinkage weight α is fitted on validation rows by zero-intercept least-squares regression of (y − b) on (f − b), clipped to [0, 1] (defaulting to 0 if the denominator vanishes), and applied unchanged on the test set as ŷ = b + α(f − b).

## Repository Structure

- prepare.py: Builds molecular fingerprints, transforms gene expression inputs, and generates five-fold splits.
- restore_splits.py: Validates local response tables and restores the study five-fold partitions from the companion data archive.
- run.py: Assembles the model, executes two-stage training, and runs evaluation.
- mechsyn/modules.py & mechsyn/models.py: Define the molecular and cell-line encoders, context interaction modules, path encoder, MExD decoder, and prediction layers.
- mechsyn/fusion.py & mechsyn/batches.py: Implement dual-branch fusion and packed candidate path batching.
- mechsyn/train_manager.py: Implements the two-stage losses, optimizer scheduling, and validation-based checkpoint selection.
