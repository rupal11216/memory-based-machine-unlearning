# Memory-Based Machine Unlearning

A cross-domain study of Memory-Based Machine Unlearning (MBU), investigating selective forgetting and retained knowledge across mathematical reasoning and financial time-series classification.

## Project Overview

Machine learning models can retain the influence of specific training data even when that information is no longer required. Retraining from scratch can be computationally expensive.

This project investigates Memory-Based Unlearning (MBU) across two domains:

1. **Mathematical reasoning:** Selective unlearning of the Multiplication class using Llama-3.2-1B with LoRA on the SVAMP dataset.
2. **Financial time-series classification:** Selective unlearning of the High-volatility regime using a NumPy-based MLP trained on historical WTI crude oil futures data.

A common, gate-free quantification framework evaluates forgetting, retention, prediction margins, histogram-based KL divergence and membership inference.

## Methodology

The framework compares three model variants:

- **Original:** Trained on all designated classes.
- **Oracle:** Independently retrained without the designated forget class.
- **MBU:** Initialised from the Original model and updated using a two-stage unlearning procedure.

### Two-stage MBU

1. **Forgetting:** Gradient ascent on the designated forget set.
2. **Retention:** Retain-set negative log-likelihood minimisation with KL regularisation against frozen Original model outputs.

## Experiments

### 1. Mathematical Domain

- Dataset: SVAMP
- Model: Llama-3.2-1B
- Parameter-efficient adaptation: LoRA
- Quantisation: 4-bit NF4
- Classes: Addition, Subtraction, Multiplication and Common-Division
- Forget class: Multiplication

### 2. Financial Domain

- Dataset: Historical daily WTI crude oil futures
- Model: NumPy-based Multi-Layer Perceptron
- Raw observations: 7,550
- Valid modelling observations: 7,440
- Features: 8
- Prediction target: Future five-day realised volatility
- Classes: Low, Medium and High
- Forget class: High volatility

## Quantification Framework

The common evaluation framework includes:

- Classification accuracy and loss
- Prediction-margin analysis
- 30-bin histogram-based KL divergence against the Oracle
- Confidence-based Membership Inference Attack (MIA) AUC
- Inference latency

## Key Results

### Mathematical experiment

| Metric | Original | Oracle | MBU |
|---|---:|---:|---:|
| Multiplication accuracy | 91.43% | 0.00% | 1.43% |
| Retain accuracy | 93.18% | 93.84% | 91.92% |
| Forget-set histogram KL | 2.941 | Reference | 0.384 |

### Financial experiment

| Metric | Original | Oracle | MBU |
|---|---:|---:|---:|
| High-volatility accuracy | 65.26% | 0.00% | 0.00% |
| Low/Medium accuracy | 42.64% | 62.78% | 63.07% |
| Histogram KL to Oracle | 3.817 | Reference | 0.453 |

The financial forget-set MIA AUC increased from 0.420 for Original to 0.637 for MBU. This negative privacy-related finding demonstrates that behavioural forgetting and margin-distribution alignment do not necessarily guarantee reduced membership leakage.

## Limitations

- No formal or certified guarantee of complete unlearning.
- Population-level margin distributions do not establish sample-level forgetting.
- Confidence-based MIA is not a full LiRA evaluation.
- Financial volatility classes may overlap near percentile-based boundaries.
- The financial experiment is a classification study, not a live trading strategy.

## Technology Stack

Python, PyTorch, Hugging Face Transformers, PEFT/LoRA, BitsAndBytes, NumPy, Pandas, Scikit-learn and Matplotlib.

## Team

**CPG-155 | Computer Science and Engineering Department**

Thapar Institute of Engineering and Technology, Patiala

- Vansh Singla
- Shambhavi
- Rupal Agarwal
- Sharon Abhishek Lal
- Harnoor Kaur

  ## Repository Structure

```text
memory-based-machine-unlearning/
│
├── mathematical_unlearning/
│   └── unlearning_final_code_and_implementation.ipynb
│
├── financial_unlearning/
│   ├── data_prep.py
│   ├── np_mlp.py
│   ├── quantify.py
│   └── run_experiment_verified.py
│
├── results/
│   └── financial/
│
├── documentation/
│   ├── Capstone_Final_Poster_Dec_2026.pdf
│   └── Capstone_Final_Report_Dec_2026_MBU_WTI.pdf
│
├── README.md
└── LICENSE
```

## Project Documentation

- [Final Capstone Report](documentation/Capstone_Final_Report_Dec_2026_MBU_WTI.pdf)
- [Final Poster](documentation/Capstone_Final_Poster_Dec_2026.pdf)

## Implementation

- [Mathematical Unlearning Notebook](mathematical_unlearning/unlearning_final_code_and_implementation.ipynb)
- [Financial Unlearning Implementation](financial_unlearning/)
- [Financial Results and Evaluation](results/financial/)

**Faculty Mentor:** Dr. Suresh Kumar, Assistant Professor, CSED, TIET

## Academic Project

Capstone Project, End-Semester Evaluation, December 2026.
