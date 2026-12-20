# Imbalanced tabular classification: a Kaggle class competition

ICS 485 (Machine Learning) course project, KFUPM, fall 2025 (term 251). This repository holds Omar Abdalla's copy of the notebooks.

The course's project description is in [`docs/project-handout.pdf`](docs/project-handout.pdf).

The course ran a private Kaggle competition on an anonymised tabular dataset: eleven features (`f1` to `f11`, one of them categorical, three with missing values) and a binary label, `circle` or `square`, with `circle` the minority class. Submissions were scored by F1 on the minority class.

## Part A: the full workflow ([`part_a_modelling.ipynb`](part_a_modelling.ipynb))

- **Inspection.** `f7` turned out to be `f2` rescaled, so it was dropped. `f5`, `f6`, `f8` and `f9` are strongly correlated with each other. Whether `f10` is missing is itself predictive: a missing value points to `square`.
- **Feature selection.** Mutual information, correlation, L1 (Lasso) and XGBoost importance, compared in one table. `f3`, `f2` and `f4` came out strong on every measure; `f6` and `f9` matter only non-linearly.
- **Models.** Logistic regression, SVM, KNN, decision trees, neural networks, random forest, XGBoost, LightGBM and CatBoost, each tuned with cross-validation and a tuned decision threshold, then stacked and blended using out-of-fold predictions.
- **What did not help.** Oversampling the minority class (leaderboard 0.28), cluster features, target encoding of the categorical column, and generated interaction features.

| Submission | Leaderboard F1 |
|---|---|
| Logistic regression, oversampled | 0.282 |
| KNN, tuned | 0.308 |
| Decision tree, tuned, 10 folds | 0.552 |
| SVM, tuned threshold | 0.593 |
| Best ensemble (XGBoost-led) | **0.688** |

On out-of-fold predictions the best blend (70% XGBoost, 20% LightGBM, 10% CatBoost, threshold 0.39) reached F1 0.70. The notebook closes by noting that TabPFN, a pretrained model for small tables tried separately, did better than all of these.

## Part B: active learning ([`part_b_active_learning.ipynb`](part_b_active_learning.ipynb))

How many labels does the model need? Starting from a small labelled pool, the notebook adds 30 samples per round chosen by least-confidence sampling, then by entropy sampling. Both reach minority-class F1 0.51 with 350 labels.

## Running

The notebooks were written for Google Colab and read `dataset-train-vf.csv` and `dataset-test-vf.csv` from Google Drive. The competition data belongs to the course and is not included.
