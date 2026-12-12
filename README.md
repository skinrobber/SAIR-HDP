# SAIR-HDP

Semantic Anchor and Intra-Project Ranking for Multi-Source Heterogeneous Defect Prediction.

This repository contains the SAIR-HDP implementation, its fixed evaluation inputs and the three classifier-observation/boundary ablations reported in the manuscript. The reference results cover 40 project versions from 29 software systems, with seeds 11, 29 and 42. Each method has 120 target-seed cases.

SAIR-HDP uses labeled source projects and a 20% target-label budget. It excludes every release of the target software system from the source candidates. Target feature profiles use all target observations, including the unlabeled test observations, so this is a transductive, partially labeled setting.

## Install

The recorded experiments used Python 3.9.25. Use the pinned dependencies to replay the numerical results.

```bash
conda create -n sair-hdp python=3.9.25
conda activate sair-hdp
python -m pip install numpy==1.26.4 pandas==1.5.3 scipy==1.13.1 scikit-learn==1.6.1 imbalanced-learn==0.12.4 joblib==1.5.3 threadpoolctl==3.6.0
```

For an existing Python 3.9 environment, run the pip command above. Training runs on CPU and does not need CUDA or PyTorch. The experiment runner checks all dataset hashes against `data/manifest.csv` before fitting.

## Run an experiment

Start with one target and one seed:

```bash
python main.py --targets AEEEM/EQ --seeds 11 --output runs/eq
```

Run the full model evaluation or the model with all three ablations:

```bash
python main.py --output runs/model
python main.py --suite ablation --output runs/ablation
```

Target selection changes which projects are evaluated. It leaves the 40-project candidate source pool intact. A repeated command resumes completed cases only when code, input hashes, settings and environment match its manifest. For changed settings, choose a new output directory. Recorded evidence lives in `results/reference/`; fresh runs belong in `runs/`.

To rebuild reference tables without training:

```bash
python main.py --report-only results/reference --output runs/reference_tables
```

## Contents

| Path | Contents |
| --- | --- |
| `sair_hdp.py` | Metric dictionary, data loading, splits, model and evaluation metrics |
| `main.py` | Calibration, experiment runner, ablations and result tables |
| `data/` | Forty benchmark files and their hash/provenance manifest |
| `results/reference/` | Recorded case metrics, predictions, folds and fit records |
| `supplement/` | Technical supplement and metric audits |

The system-macro SAIR-HDP reference scores are AUC 0.7797, G-Mean 0.6456, F1 0.4867, precision 0.4384, recall 0.5612 and Pf 0.1895. Average seeds within each release, then releases within each software system, then systems. Averaging all test observations or all releases directly gives a different estimand.

See [the supplement](supplement/README.md) for the full protocol and the limits of these developmental results.

## Licensing

No software license has been selected for this package. The benchmark datasets retain their upstream rights; their redistribution terms have not been certified. Known source records appear in `data/manifest.csv` and the supplement. Python dependencies are installed separately under their respective licenses.
