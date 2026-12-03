# FraudGuard AI --- MVP Specification

**Project title:** FraudGuard AI -- Intelligent Credit Card Fraud
Detection System\
**Document:** Minimum Viable Product (MVP)\
**Version:** 1.0\
**Project type:** Supervised machine learning, binary classification\
**Target variable:** `Class` (`0` = legitimate transaction, `1` =
fraudulent transaction)

------------------------------------------------------------------------

## 1. Project Overview

FraudGuard AI is a machine-learning application designed to classify
credit card transactions as legitimate or potentially fraudulent. The
MVP will establish a complete, working baseline: load and inspect the
dataset, prepare the data, train and compare five classification
algorithms, save the selected model with its preprocessing steps, and
provide a simple web interface for predictions.

The project uses the Credit Card Fraud Detection dataset, subject to
confirmation that the instructor approves the dataset and that it meets
the assignment's uniqueness requirements.

## 2. Problem Statement

Credit card fraud can cause financial losses for cardholders and
financial institutions. This project aims to use historical transaction
data to train machine-learning classifiers that identify patterns
associated with fraudulent transactions. The trained model will classify
a transaction as legitimate or fraudulent and present the result through
a simple application.

## 3. MVP Goals

The MVP will:

1.  Load the transaction dataset from a CSV file.
2.  Inspect its structure, data types, missing values, duplicate records
    and target distribution.
3.  Perform exploratory data analysis (EDA) with clear plots and written
    observations.
4.  Prepare features and target without data leakage.
5.  Train the five selected classification algorithms.
6.  Evaluate and compare models using metrics appropriate for imbalanced
    classification.
7.  Tune model hyperparameters using cross-validation.
8.  Save the complete fitted preprocessing-and-model pipeline.
9.  Provide a Streamlit interface for transaction prediction and model
    results.

## 4. Dataset

**Proposed dataset:** Credit Card Fraud Detection\
**Proposed source:** Kaggle ---
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\
**Expected file:** `creditcard.csv`

The commonly distributed version contains 284,807 transactions and 31
columns: `Time`, `Amount`, 28 anonymized features (`V1`--`V28`) and the
target column `Class`. It is commonly described as containing 492
fraudulent transactions. These figures must be verified against the
downloaded file rather than assumed.

### Target definition

  Value   Meaning
  ------- ------------------------
  `0`     Legitimate transaction
  `1`     Fraudulent transaction

The dataset is highly imbalanced. Accuracy alone is therefore not an
adequate measure of model quality.

## 5. Selected Machine-Learning Algorithms

The MVP will train and compare these five classifiers:

1.  Logistic Regression
2.  Decision Tree Classifier
3.  Random Forest Classifier
4.  Support Vector Machine (SVM)
5.  XGBoost Classifier

The final model will be selected using validation results and the
project's fraud-detection priorities, especially the balance between
detecting fraud and limiting false alarms. The best model will not be
chosen by accuracy alone.

## 6. Functional Requirements

### 6.1 Data loading and inspection

-   Read `creditcard.csv` with Pandas.
-   Display dataset dimensions, columns, data types and sample records.
-   Count missing values and duplicate rows.
-   Report the number and percentage of each target class.
-   Verify that the target contains the expected binary labels.

### 6.2 Exploratory Data Analysis

Create appropriate visualizations, such as:

-   Legitimate versus fraudulent transaction counts.
-   Class distribution percentages.
-   Transaction amount distributions.
-   Transaction time distributions.
-   Feature distributions and selected feature relationships.
-   Correlation heatmap.

Each visualization must be accompanied by a short interpretation based
on the actual dataset results.

### 6.3 Preprocessing and leakage prevention

-   Separate input features from the `Class` target.
-   Define the train, validation and test strategy before fitting
    transformations.
-   Fit scaling, imputation or other learned transformations using
    training data only.
-   Use a scikit-learn `Pipeline` or `ColumnTransformer` where
    appropriate.
-   If class resampling (for example, SMOTE) is used, apply it only to
    training folds through an imbalanced-learn pipeline. Never resample
    the validation or test data.
-   Keep the test set untouched until final evaluation.
-   Document any records removed and the reason for removal.

The split strategy must be justified. Because the records include a
transaction-time field, consider whether a time-aware evaluation is
appropriate. If a stratified random split is selected instead, explain
its limitations and use it consistently.

### 6.4 Feature selection and feature engineering

The full assignment requires at least three feature-selection
techniques. The project should compare and document at least three
suitable methods, such as:

-   Filter method: mutual information or statistical feature scoring.
-   Wrapper method: Recursive Feature Elimination (RFE).
-   Embedded method: model-based feature importance or L1-regularized
    selection.

Feature selection must be fitted using training data only. Record the
selected features and compare results with an appropriate baseline.

Feature engineering may include carefully justified transformations or
derived variables, such as a transformed transaction amount. Do not
assume a transformation improves performance; verify it experimentally.

### 6.5 Model training and tuning

-   Train all five selected algorithms.
-   Establish baseline results before optimization.
-   Tune meaningful hyperparameters for each model using `GridSearchCV`
    or `RandomizedSearchCV`.
-   Use cross-validation on training data only.
-   Use a scoring strategy suitable for imbalanced fraud detection, such
    as average precision or recall, depending on the stated objective.
-   Record parameter ranges, best parameters, cross-validation scores
    and runtime where practical.

### 6.6 Evaluation

Report, at minimum:

-   Precision
-   Recall
-   F1-score
-   ROC-AUC
-   PR-AUC / average precision
-   Confusion matrix

Also include:

-   Baseline-versus-optimized comparison.
-   Training-versus-validation/test performance comparison.
-   Discussion of false positives and false negatives.
-   Analysis of possible overfitting and model limitations.

Do not report invented or estimated performance values. All results must
come from executed experiments.

### 6.7 Model persistence

-   Save the complete fitted pipeline, including preprocessing and the
    selected classifier, using Joblib.
-   Save the model metadata needed by the application, such as the
    expected input feature names and order.
-   Load the saved artifact in the Streamlit application.
-   Confirm that a saved-and-reloaded pipeline produces the same
    prediction as the in-memory pipeline for a test example.

### 6.8 Streamlit application

The MVP application should provide these pages or sections:

  -----------------------------------------------------------------------
  Page / section                      Minimum functionality
  ----------------------------------- -----------------------------------
  Dashboard                           Dataset size and class-distribution
                                      summary

  Fraud Detection                     Accept transaction feature values
                                      and return a prediction

  Model Comparison                    Display actual evaluation metrics
                                      for the five models

  About                               Explain the project, dataset and
                                      limitations
  -----------------------------------------------------------------------

Prediction output must clearly show:

-   **Legitimate (Class 0)** or **Potentially fraudulent (Class 1)**.
-   The predicted class.
-   A fraud probability or score only if the selected model and pipeline
    provide a properly interpreted probability.
-   A clear notice that the output is a machine-learning prediction, not
    a guaranteed financial decision.

The application must validate inputs and use the exact feature order
expected by the saved pipeline.

## 7. Non-Functional Requirements

-   Reproducible experiments with documented random seeds where
    applicable.
-   Clear, readable and modular Python code.
-   No data leakage between training and evaluation.
-   Consistent preprocessing during training and inference.
-   Helpful error messages for invalid input or missing model files.
-   No real card numbers, personal customer information or live payment
    processing.
-   No claim that the prototype is suitable for production banking
    decisions.

## 8. Technology Stack

  -----------------------------------------------------------------------
  Purpose                             Technology
  ----------------------------------- -----------------------------------
  Language                            Python

  Notebook / development              Jupyter Notebook or VS Code

  Data handling                       Pandas, NumPy

  Visualization                       Matplotlib, Seaborn

  Machine learning                    scikit-learn

  Gradient boosting                   XGBoost

  Optional resampling                 imbalanced-learn

  Hyperparameter tuning               GridSearchCV / RandomizedSearchCV

  Model persistence                   Joblib

  Web application                     Streamlit

  Version control                     Git and GitHub

  Deployment                          Streamlit Community Cloud, subject
                                      to deployment compatibility
  -----------------------------------------------------------------------

## 9. Proposed Repository Structure

``` text
fraudguard-ai/
├── data/
│   └── README.md
├── notebooks/
│   ├── 01_data_inspection_eda.ipynb
│   ├── 02_preprocessing_feature_selection.ipynb
│   ├── 03_model_training_tuning.ipynb
│   └── 04_final_evaluation.ipynb
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluate.py
├── models/
│   └── README.md
├── app/
│   └── streamlit_app.py
├── reports/
│   └── figures/
├── tests/
├── requirements.txt
├── README.md
└── MVP.md
```

Do not commit the dataset or trained model artifacts to a public
repository unless their licensing, size and sharing terms have been
checked. If the dataset is not committed, document how to download it
and where to place it. Keep API keys and other secrets out of Git.

## 10. MVP Acceptance Criteria

The MVP is considered complete when:

-   [ ] The approved dataset loads successfully.
-   [ ] Dataset shape, columns, missing values, duplicates and class
    counts are documented.
-   [ ] EDA plots and interpretations are included.
-   [ ] The data split and leakage-prevention approach are documented.
-   [ ] At least three feature-selection methods are implemented and
    compared.
-   [ ] Feature engineering decisions are documented and tested.
-   [ ] All five selected classifiers are trained.
-   [ ] Baseline and tuned results are compared.
-   [ ] Hyperparameter tuning uses cross-validation on training data
    only.
-   [ ] The final test evaluation includes precision, recall, F1,
    ROC-AUC, PR-AUC and a confusion matrix.
-   [ ] Error analysis and overfitting discussion are included.
-   [ ] The complete preprocessing-and-model pipeline is saved and
    reloaded successfully.
-   [ ] The Streamlit app accepts valid transaction features and
    displays a prediction.
-   [ ] The app displays actual model evaluation results.
-   [ ] Setup and run instructions are documented in the repository
    README.

## 11. Out of Scope for the MVP

The MVP will not:

-   Connect to a real bank, card network or payment gateway.
-   Process live credit card transactions.
-   Store real cardholder or payment credentials.
-   Automatically block or approve real payments.
-   Claim regulatory compliance or production-grade fraud prevention.
-   Guarantee detection of every fraudulent transaction.

These capabilities would require additional security, privacy,
compliance, operational monitoring and validation work beyond this
academic prototype.

## 12. Risks and Mitigations

  -----------------------------------------------------------------------
  Risk                                Mitigation
  ----------------------------------- -----------------------------------
  Severe class imbalance              Use suitable metrics; evaluate
                                      class weighting and training-only
                                      resampling

  Data leakage                        Fit preprocessing and feature
                                      selection inside training pipelines
                                      and folds

  False negatives                     Examine recall and false-negative
                                      cases carefully

  False positives                     Examine precision and the
                                      operational cost of false alarms

  Overfitting                         Use cross-validation and a final
                                      untouched test set

  Large or slow model searches        Start with reasonable parameter
                                      ranges and use randomized search
                                      where appropriate

  Dataset approval or uniqueness      Obtain instructor approval before
  concerns                            treating the dataset as final
  -----------------------------------------------------------------------

## 13. Deliverables

The planned project deliverables are:

1.  Dataset source and data dictionary / feature explanation.
2.  EDA and preprocessing notebooks.
3.  Feature-selection and feature-engineering experiments.
4.  Training, tuning and evaluation notebooks or scripts.
5.  Saved complete model pipeline.
6.  Working Streamlit application.
7.  GitHub repository with setup instructions.
8.  Technical report and user manual.
9.  Presentation and demonstration materials.
10. Public deployment link, if deployment is supported and completed.

------------------------------------------------------------------------

**Important:** This document defines the MVP scope. It does not claim
that the work has already been implemented, that the dataset has been
approved, or that any model has achieved a particular score. Dataset
statistics, experiment results and final model choice must be verified
and reported from the actual project runs.
