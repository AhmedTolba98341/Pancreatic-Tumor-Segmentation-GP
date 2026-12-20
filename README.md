# PancreasAI: From Pancreatic CT to Clinician-Verified Insight

Graduation project (Team 28DSAI), School of Computational Sciences and Artificial Intelligence, Zewail City of Science, Technology and Innovation, 2026–2027.

> **Research prototype – not for clinical use.** PancreasAI is not a medical device and does not diagnose cancer or replace a radiologist.

## Overview

PancreasAI is a planned system that segments the pancreas and suspicious lesions in abdominal CT scans, measures the lesions, and lets a radiologist correct and approve every finding before it reaches a report.

The main research question is: **does anatomical context improve pancreatic tumour segmentation compared with using the CT scan alone?**

## Project status

Requirements are complete (Milestone 5). The repository currently contains project documents only; code and results will be added as the work progresses. No final test results have been produced yet.

## Planned models

| Model | Task | Approach | Dataset |
|---|---|---|---|
| 1 | Segment the pancreas (head, body, tail), duct and surrounding structures | nnU-Net v2 | PanTS |
| 2 | Segment pancreatic lesions | nnU-Net v2, with and without anatomy | PanTS; external evaluation on PANORAMA |
| 3 | Estimate case-level PDAC vs non-PDAC probability | 3D ResNet-18 | PANORAMA |
| 4 | Estimate tumour origin from sequencing data (experimental) | LightGBM | AACR Project GENIE |

PDAC is pancreatic ductal adenocarcinoma. Model 4 is a separate module: imaging and genomic results are never combined into one prediction.

## Core experiments

All four use the same nnU-Net configuration, preprocessing, epoch budget and evaluation cases.

| Experiment | Lesion model input | Purpose |
|---|---|---|
| A | CT only | Baseline |
| B | CT + expert anatomy masks | Reference condition; not deployable, as new patients have no expert masks |
| C | CT + anatomy predicted by Model 1 | Deployable candidate |
| D | CT only, with anatomy as extra output labels | Secondary comparison |

The primary comparison is the paired difference in tumour Dice between C and A on the locked PanTS test set. A null or negative result will be reported as a valid finding.

## Documents

| Document | File |
|---|---|
| Project proposal | [PDF](docs/01-proposal/28DSAI_Proposal_2026.pdf) |
| Market visibility report | [PDF](docs/02-market-visibility/28DSAI_Market_Visibility_Report_2026.pdf) |
| Midsemester presentation | [PowerPoint](docs/03-midsemester-presentation/28DSAI_Midsemester_Presentation.pptx) |
| Requirements specification (SRS) | [PDF](docs/04-srs/28DSAI_Milestone5_SRS.pdf) |

The proposal and market report describe an earlier scope, a comparison of four levels of anatomical input. The SRS is the current specification.

## Data

Datasets, adapted copies and trained weights are **not** included in this repository. Obtain the data from its owners and follow their terms:

- [PanTS](https://github.com/MrGiovanni/PanTS): non-commercial use only
- [PANORAMA](https://panorama.grand-challenge.org/datasets-imaging-labels/): CC BY-NC 4.0
- [AACR Project GENIE](https://aacrprojectgenie.org/data/): account and acceptance of the Terms of Access required

## Team

- Nadeen Ayman
- Ahmed Assem
- Ahmed Ihab
- Khaled Mohsen

**Supervisor:** Dr. Mohamed Ghalwash<br>
**TA co-supervisor:** Eng. Mariem Abdou
