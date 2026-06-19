# Adaptive Fraud Detection on Mobile Money Transactions

Final-year project for **Intelligent Adaptive Systems (6COM2007)**, BSc Computer Science (AI), Semester B 2026.

## Overview

This project implements an adaptive machine learning system for detecting fraudulent mobile-money transactions in the presence of concept drift. A Random Forest classifier is trained on the PaySim dataset and evaluated under a streaming simulation in which the model retrains on each incoming batch of confirmed labels.

The adaptive model achieves a mean fraud recall of **0.845** across the streaming test period, compared to **0.753** for a frozen static baseline — an absolute improvement of **9.2 percentage points** validating that incremental retraining materially improves fraud detection under non-stationary conditions.

## Results

![Static vs Adaptive Recall](static_vs_adaptive.png)

| Metric | Static baseline | Adaptive model |
|--------|----------------|----------------|
| Mean fraud recall | 0.753 | 0.845 |
| Worst-batch recall | 0.647 (Batch 3) | 0.780 (Batch 2) |
| Batches won | 0 | 9 of 10 (1 tie) |

## Dataset

This project uses the [PaySim mobile-money simulator dataset](https://www.kaggle.com/datasets/amanalisiddiqui/fraud-detection-dataset) by Lopez-Rojas, Elmir and Axelsson (2016), redistributed via Kaggle. The CSV (~470MB) is not included in this repository. To reproduce results, download `Fraud.csv` from Kaggle and place it in this directory.

## Files

- `iasproject.py` — main pipeline: data loading, preprocessing, baseline training, adaptive streaming simulation, artefact saving
- `demo.py` — loads saved artefacts and displays results (runs in seconds, no retraining)
- `plots.py` — generates the static-vs-adaptive comparison figure
- `baseline_model.pkl`, `adaptive_model.pkl`, `scaler.pkl` — saved scikit-learn models
- `static_recalls.npy`, `adaptive_recalls.npy` — per-batch recall arrays
- `system_architecture.png`, `static_vs_adaptive.png` — figures from the report

## Running the Demo

```bash
pip install pandas numpy scikit-learn matplotlib joblib seaborn
python demo.py
```

This loads the pre-trained models and pre-computed results, printing per-batch recall and displaying the comparison plot.

## Running the Full Pipeline

Requires `Fraud.csv` from Kaggle placed in the project directory.

```bash
python iasproject.py
```

This trains the baseline (~5 minutes on 5M rows), runs the adaptive streaming simulation (~10 minutes), and saves all artefacts.

## Key Implementation Notes

- **Time-based train/test split** (80/20 by transaction timestamp) prevents future-data leakage.
- **Class-weighted Random Forest** addresses the 0.13% fraud imbalance without distorting the temporal signal.
- **Predict-before-learn** discipline ensures honest evaluation: each batch is predicted on before its labels are absorbed into training.
- **NumPy array accumulation** (`np.vstack` / `np.concatenate`) used instead of Python list growth to avoid memory exhaustion at scale.

## Author

Mah Rukh Mazhar
SCSJ2301087
BSc Computer Science (AI), SEGi University / University of Hertfordshire