
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    confusion_matrix
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

DATA_PATH = Path("data/processed/credit_risk_cleaned.csv")
MODEL_PATH = Path("reports/credit_risk_model.joblib")
IMAGE_DIR = Path("images")

IMAGE_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATA AND MODEL
# ==========================================

print("LOADING MODEL AND DATA")
print("======================")

df = pd.read_csv(DATA_PATH)

model = joblib.load(MODEL_PATH)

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
# 3. RECREATE THE SAME TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

print("Model loaded successfully.")


# ==========================================
# 4. ROC CURVE
# ==========================================

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_probability
)

auc = roc_auc_score(y_test, y_probability)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Logistic Regression (AUC = {auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("Credit Risk Model - ROC Curve")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    IMAGE_DIR / "roc_curve.png",
    dpi=300
)

plt.close()

print("ROC curve saved.")


# ==========================================
# 5. CONFUSION MATRIX HEATMAP
# ==========================================

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(7, 6))

image = ax.imshow(cm, interpolation="nearest")

fig.colorbar(image, ax=ax)

ax.set_title("Credit Risk - Confusion Matrix")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(["No Default", "Default"])
ax.set_yticklabels(["No Default", "Default"])

for i in range(2):
    for j in range(2):
        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="white" if cm[i, j] > cm.max() / 2 else "black",
            fontsize=12
        )

plt.tight_layout()

plt.savefig(
    IMAGE_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

print("Confusion matrix saved.")


# ==========================================
# 6. FEATURE COEFFICIENT ANALYSIS
# ==========================================

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()

coefficients = classifier.coef_[0]

importance = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients
})

importance = importance.sort_values(
    by="coefficient"
)

# Select the 10 lowest and 10 highest coefficients.
selected = pd.concat([
    importance.head(10),
    importance.tail(10)
])

plt.figure(figsize=(11, 8))

plt.barh(
    selected["feature"],
    selected["coefficient"]
)

plt.axvline(0, linestyle="--")

plt.xlabel("Logistic Regression Coefficient")
plt.ylabel("Feature")

plt.title("Credit Risk - Feature Coefficients")

plt.tight_layout()

plt.savefig(
    IMAGE_DIR / "feature_coefficients.png",
    dpi=300
)

plt.close()

print("Feature coefficient chart saved.")


# ==========================================
# 7. EXPORT FEATURE COEFFICIENTS
# ==========================================

importance.to_csv(
    "reports/feature_coefficients.csv",
    index=False
)


# ==========================================
# 8. COMPLETION
# ==========================================

print("\nVISUALIZATION COMPLETED")
print("=======================")

print("Generated files:")

print("images/roc_curve.png")
print("images/confusion_matrix.png")
print("images/feature_coefficients.png")

print("reports/feature_coefficients.csv")
