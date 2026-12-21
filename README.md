# Random Forest vs Classification Tree vs kNN for Multiclass Network Intrusion Detection

Machine Learning 441, Stellenbosch University (2026)

## Problem

My [earlier study](https://github.com/heetaamin/ml-assignment2) found that a classification tree beat k-nearest neighbours (kNN) on the UNSW-NB15 intrusion detection dataset (normal traffic plus nine attack categories). Single trees are unstable, though: a small change in the training data produces a different tree.

This project asks whether a **random forest** improves on the single tree, and **where the improvement comes from**: bootstrap aggregation, random feature selection, or something else. Five research questions and hypotheses were set before any experiments were run.

## Fixing the earlier benchmark first

While setting up this study I found two flaws in my previous benchmark and corrected them:

1. **Conflicting labels:** identical feature vectors appeared with different class labels. These were resolved to the majority label, after comparing three treatments.
2. **Optimistic evaluation:** parameters had been tuned on a fold that was also used for evaluation. This study reserves a stratified 20% test set *before any tuning*, and every transformation is fitted on training data only.

## Approach

- All three models were evaluated on identical partitions: five stratified cross-validation folds on the development set, plus the held-out test set (five random seeds).
- Experiments covered the number of trees, the share of features considered at each split, tree depth and pruning, and the strength of minority-class oversampling. AdaBoost was evaluated as a reference.
- Metric: macro-averaged F1-score over the 10 classes.
- Statistics: Friedman test, then pairwise paired t-tests and the Nadeau–Bengio corrected resampled t-test (because cross-validation training sets overlap), with Holm correction for multiple comparisons.
- Compared feature relevance across models using impurity importance, permutation importance and mutual information, with Spearman rank correlation between the rankings.

## Results

| Model | Test macro-averaged F1 (mean over 5 seeds) |
| --- | --- |
| Random forest (200 trees) | **0.748** |
| Classification tree | 0.679 |
| kNN | 0.637 |

All differences were statistically significant under cross-validation.

- A random forest with **default settings did not beat the pruned tree**. The gain came from considering **50% of features at each split** and **stronger oversampling (10x)** of the minority classes.
- Pruning **helped the single tree but hurt the forest**.
- The random forest raised **fewer false alarms**: it misclassified fewer normal connections as attacks.

## Repository structure

| Notebook | Purpose |
| --- | --- |
| `00_data_and_splits.ipynb` | Data cleaning, conflicting-label treatment, test set and fold creation |
| `01_baselines.ipynb` | Classification tree and kNN baselines |
| `02_rf_experiments.ipynb` | Random forest experiments for each research question |
| `03_final_evaluation.ipynb` | Final models on the held-out test set and statistical tests |
| `04_figures.ipynb` | Figures for the report |

## Tools

Python, scikit-learn 1.6.1, imbalanced-learn 0.14.2, pandas, Google Colab

## Report

[Full report (PDF)](27081532RW441assignment4.pdf)
