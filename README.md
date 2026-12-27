# Credit Risk Prediction Model

## Project Overview
A machine learning experiment that uses borrower and loan data to forecast the probability of loan default.

For handling numerical and categorical features, the project employs Logistic Regression with a preprocessing pipeline.

## Dataset
- Source: [Kaggle – Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)
- Original records: 32,581
- Target variable: `loan_status`
- `0`: No default
- `1`: Default

The dataset is not included in this repository. Download it from Kaggle and place `credit_risk_dataset.csv` inside `data/raw/`.

## Methodology
1. Data cleaning and duplicate removal.
2. Removal of invalid records.
3. Exclusion of `person_age`, `loan_grade`, and `loan_int_rate`.
4. Stratified 80/20 train-test split.
5. Missing-value imputation.
6. Numerical feature scaling.
7. Categorical feature encoding.
8. Logistic Regression training.

## Model Evaluation

| Metric | Result |
|---|---:|
| ROC-AUC | 0.8040 |
| KS Statistic | 0.4616 |
| Accuracy | 0.74 |
| Default Recall | 0.70 |
| Default Precision | 0.44 |

### Confusion Matrix

| | Predicted No Default | Predicted Default |
|---|---:|---:|
| Actual No Default | 3816 | 1250 |
| Actual Default | 421 | 997 |

## Visualizations

### ROC Curve
![ROC Curve](images/roc_curve.png)

### Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

### Feature Coefficients
![Feature Coefficients](images/feature_coefficients.png)

## Limitations
- This is an educational portfolio project, not a production credit-scoring system.
- Results depend on the dataset and selected model.
- False positives and false negatives remain.
- Model coefficients indicate associations, not causation.
- The model has not undergone a formal fairness, regulatory, or production validation review.

## Technologies
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

## Project Structure
```text
credit-risk-model/
├── data/
│   ├── raw/
│   └── processed/
├── images/
├── notebooks/
├── reports/
├── src/
├── .gitignore
├── README.md
└── requirements.txt
```

## Author
Jeneel Chhatrala

GitHub: https://github.com/Jeneel0901
