# Telco Customer Churn: Comparing Five Classifiers

A university course project (ECE 461 Machine Learning, University of Thessaly) that compares Logistic Regression, SVM (RBF), Random Forest, XGBoost and an MLP for predicting customer churn on the IBM Telco dataset (7,043 customers), and compares the results with Zerine et al. (2026), [Explainable churn prediction in telecom with tabular ML](https://doi.org/10.1007/s44163-026-00983-0).

The assignment was to build the comparison with the help of an AI chatbot. The notebook adapts the classification lab of ISLP, Chapter 4.

## Method

Stratified 75/25 train/test split, grid search with 5-fold cross-validation, and a decision threshold chosen to maximize F1 on out-of-fold predictions of the training set.

## Results (test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.761 | 0.535 | 0.758 | 0.627 | 0.846 | 0.636 |
| SVM (RBF) | 0.752 | 0.523 | 0.745 | 0.615 | 0.822 | 0.586 |
| Random Forest | 0.764 | 0.542 | 0.717 | 0.618 | 0.824 | 0.601 |
| MLP | 0.731 | 0.496 | 0.775 | 0.605 | 0.821 | 0.587 |
| XGBoost | 0.725 | 0.489 | 0.792 | 0.605 | 0.820 | 0.608 |

Logistic Regression has the highest F1. With McNemar's test its difference from SVM and Random Forest is not significant, while its difference from XGBoost and MLP is.

## How to run

1. Download the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and save it as `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`.
2. Run `pip install -r requirements.txt`.
3. Run `jupyter notebook churn_classifier_comparison.ipynb`.

The last sections need [Ollama](https://ollama.com) with a local Qwen model. The context given to the model in the notebook contains F1 scores from an earlier experiment, so its answers are not reliable. The report discusses this.
