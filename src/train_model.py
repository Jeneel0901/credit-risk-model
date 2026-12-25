
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

DATA_PATH = Path("data/processed/credit_risk_cleaned.csv")
MODEL_PATH = Path("reports/credit_risk_model.joblib")

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLOADING DATASET")
print("================")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# ==========================================
# 3. FEATURE SELECTION
# ==========================================

X = df.drop(
    columns=[
        "loan_status",
        "person_age",
        "loan_grade",
        "loan_int_rate"
    ]
)

y = df["loan_status"]


# ==========================================
# 4. IDENTIFY FEATURE TYPES
# ==========================================

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str", "string"]
).columns.tolist()

print("\nNUMERIC FEATURES")
print(numeric_features)

print("\nCATEGORICAL FEATURES")
print(categorical_features)


# ==========================================
# 5. NUMERIC PIPELINE
# ==========================================

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)


# ==========================================
# 6. CATEGORICAL PIPELINE
# ==========================================

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)


# ==========================================
# 7. COMBINE PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# ==========================================
# 8. SPLIT DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDATA SPLIT")
print("==========")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining distribution:")
print(y_train.value_counts(normalize=True))

print("\nTesting distribution:")
print(y_test.value_counts(normalize=True))


# ==========================================
# 9. BUILD MODEL
# ==========================================

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),

        (
            "classifier",
            LogisticRegression(
                solver="liblinear",
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ]
)


# ==========================================
# 10. TRAIN MODEL
# ==========================================

print("\nTRAINING CREDIT RISK MODEL")
print("==========================")

model.fit(X_train, y_train)

print("Training completed successfully.")


# ==========================================
# 11. GENERATE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]


# ==========================================
# 12. MODEL EVALUATION
# ==========================================

auc = roc_auc_score(
    y_test,
    y_probability
)

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_probability
)

ks_statistic = max(tpr - fpr)


# ==========================================
# 13. DISPLAY RESULTS
# ==========================================

print("\nMODEL EVALUATION")
print("================")

print(f"ROC-AUC Score: {auc:.4f}")

print(f"KS Statistic: {ks_statistic:.4f}")

print("\nCONFUSION MATRIX")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred
    )
)


# ==========================================
# 14. SAVE TRAINED MODEL
# ==========================================

joblib.dump(
    model,
    MODEL_PATH
)

print("\nMODEL SAVED")
print("===========")

print("Location:", MODEL_PATH)

print("\nTRAINING AND EVALUATION COMPLETED!")

