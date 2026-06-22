# PAKT: Disentangling Knowledge States with Ability and Proficiency Modeling for Knowledge Tracing

> **Preprint. Under review at IEEE Transactions on Knowledge and Data Engineering.**

**Authors:** Yingqian Bi, Jinsong Chen, Duantengchuan Li

---

## Overview

**PAKT** is a phase-aware knowledge tracing (KT) framework that decomposes student interaction sequences into *ability* and *proficiency* phases, enabling more precise modeling of the dynamic evolution of learners' knowledge states.

Existing KT methods treat the raw interaction sequence as a unified behavioral process, ignoring the phase-specific nature of learning. PAKT addresses this by:

- **Phase decomposition**: Splitting interactions into ability-building and proficiency-oriented phases via a tailored decomposition mechanism.
- **Multi-branch Transformer**: Jointly capturing phase-specific and holistic knowledge states with a type-aware readout module.
- **Causal analysis**: Revealing and mitigating the confounding bias introduced by entangling complex learning behaviors in phase-agnostic KT models.

Extensive experiments on six public benchmarks show consistent improvements over representative baselines, with a **maximum AUC gain of 1.33%** and an **average gain of 0.82%**.

---

## Requirements

- Python 3.10.13

```bash
pip install -r requirements.txt
```

Key dependencies: `torch==2.1.0`, `accelerate==0.6.2`, `scikit-learn`, `pandas`, `PyYAML`.

---

## Project Structure

```
pakt/
├── configs/
│   ├── example.yaml        # Model hyperparameter configs
│   └── best_params.yaml    # Best hyperparameters per dataset
├── dataset/                # Place preprocessed datasets here
├── models/
│   ├── pakt.py             # PAKT (proposed model)
│   ├── diskt.py            # DisKT baseline
│   ├── dkt.py              # DKT baseline
│   ├── dkvmn.py            # DKVMN baseline
│   ├── sakt.py             # SAKT baseline
│   ├── simplekt.py         # SimpleKT baseline
│   └── sparsekt.py         # SparseKT baseline
├── utils/
│   ├── config.py           # Config node utilities
│   ├── load_params.py      # Parameter loading from YAML
│   ├── augment_seq.py      # Sequence augmentation
│   └── utils.py            # General utilities
├── data_loaders.py         # Dataset and DataLoader classes
├── train.py                # Training loop
├── main.py                 # Main entry point (5-fold CV training)
└── preprocess_data.py      # Raw dataset preprocessing scripts
```

---

## Datasets

The following public benchmarks are supported:

| Dataset           | Description                    |
| ----------------- | ------------------------------ |
| `assistments09` | ASSISTments 2009               |
| `assistments17` | ASSISTments 2017               |
| `algebra05`     | KDD Cup 2010 Algebra 2005-2006 |
| `ednet`         | EdNet                          |
| `slepemapy`     | Slepemapy                      |
| `spanish`       | Spanish learning dataset       |

Raw data should be placed under `dataset/<data_name>/data.csv`. Run the preprocessing script to generate `preprocessed_df.csv`:

```bash
python preprocess_data.py --data_name assistments09 --min_user_inter_num 5 --remove_nan_skills
```

| Argument                 | Default           | Description                                 |
| ------------------------ | ----------------- | ------------------------------------------- |
| `--data_name`          | `assistments09` | Dataset to preprocess                       |
| `--min_user_inter_num` | `5`             | Minimum interactions per user               |
| `--remove_nan_skills`  | `True`          | Remove interactions with missing skill tags |

---

## Training

```bash
python main.py --model_name pakt --data_name assistments09
```

**Key arguments:**

| Argument         | Default       | Description                                                                                    |
| ---------------- | ------------- | ---------------------------------------------------------------------------------------------- |
| `--model_name` | `pakt`      | Model to train (`pakt`, `dkt`, `sakt`, `dkvmn`, `simplekt`, `diskt`, `sparsekt`) |
| `--data_name`  | `slepemapy` | Dataset name                                                                                   |
| `--lr`         | `0.001`     | Learning rate                                                                                  |
| `--batch_size` | `512`       | Batch size                                                                                     |
| `--dropout`    | `0.05`      | Dropout rate                                                                                   |
| `--optimizer`  | `adam`      | Optimizer (`adam` or `sgd`)                                                                |

Model hyperparameters are configured in `configs/example.yaml`. Results are saved to `logs/5-fold-cv/<data_name>/`.

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{bi2026pakt,
  title={Disentangling Knowledge States with Ability and Proficiency Modeling for Knowledge Tracing},
  author={Bi, Yingqian and Chen, Jinsong and Li, Duantengchuan},
  journal={IEEE Transactions on Knowledge and Data Engineering},
  year={2026},
  note={Under review}
}
```
