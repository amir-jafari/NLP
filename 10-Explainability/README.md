# Lecture 10: Explainability (LIME & SHAP)

Why did the model predict that? This lecture covers the two most widely used explanation methods,
**LIME** and **SHAP**. Each one is built **by hand first**, then used through its library, and finally applied
to find a real bug in a text classifier.

## Learning path (start here)

The notebooks are in `Lecture Code/Notebooks/`. Read them in order:

| # | Notebook | What you learn |
|---|---|---|
| 01 | `01-LIME_Explained.ipynb` | Intuition, then LIME by hand on a 2-D toy model (perturb, predict, weight, fit, read). LIME for text by hand, checked against the `lime` library. Stability and pitfalls. |
| 02 | `02-SHAP_Explained.ipynb` | Shapley values from a "fair bonus" story, the formula and the 4 fairness properties. The role of the baseline. Exact SHAP by hand, matched against `shap`. Tree/Linear/Kernel/Partition explainers. SHAP for text. A global view. LIME vs SHAP. |
| 03 | `03-LIME_Visualization.ipynb` | Tabular LIME on customer churn: rules, `show_in_notebook`, trust checks (`score`), comparing customers, SP-LIME. |
| 04 | `04-SHAP_Visualization.ipynb` | Every major SHAP plot (bar, beeswarm, scatter, waterfall, force, decision, heatmap): what question it answers and how to read it. How redundant features split the credit. |
| 05 | `05-Case_Study_Debugging_a_Text_Classifier.ipynb` | **Applied example.** A 92%-accurate newsgroup classifier turns out to rely on email headers and user names. LIME and SHAP expose it, an experiment proves it (accuracy falls to ~70% once headers are stripped), and the fixed model is re-explained. |

## Python scripts (`Lecture Code/`)

The `.py` files are compact script versions for running in an IDE:

| Script | Content |
|---|---|
| `01-LIME_by_Hand.py`, `02-SHAP_by_Hand.py` | Minimal from-scratch implementations |
| `03/04-UserCase1-*.py` | IMDB sentiment: LIME / SHAP for LR, RF and XGBoost |
| `05/06-UserCase2-*.py` | 20 Newsgroups (20 classes): LIME / SHAP for LR, RF and XGBoost |
| `07-LIME_Visualization.py`, `08-SHAP_Visualization.py` | Customer churn visualizations |

Data files: `imdb_train.csv`, `imdb_test.csv`, `Customer Churn.csv`. 20 Newsgroups is downloaded automatically by scikit-learn.

## Setup

```bash
pip install numpy pandas matplotlib scikit-learn xgboost shap lime
# Class exercise also needs:
pip install datasets
```

Tested with Python 3.12, shap 0.48, lime 0.2.0.1, scikit-learn 1.5, xgboost 3.0.

## Class exercises (`Class Ex/`)

`Class-Ex-Explainability.py` (questions) and `Class-Ex-Explainability_Sol.py` (solutions) on Amazon reviews:
global LIME, comparing SHAP across models, LIME stability, synonym perturbations, and partial dependence on text proxies.
