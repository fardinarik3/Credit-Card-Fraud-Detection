"""
Credit Card Fraud Detection - Machine Learning Comparison

"""

from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)


# 1. SETTINGS - change DATA_PATH 

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "creditcard.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "saved_models"

TEST_SIZE = 0.20
RANDOM_STATE = 42
RF_TREES = 250

TARGET = "Class"
EXPECTED_FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


# ---------------------------------------------------------------------------
# 2. LOAD DATA
# ---------------------------------------------------------------------------

def load_dataset():
    """Load the CSV and remove completely empty/unnamed columns."""
    if not DATA_PATH.exists():
        csv_files = sorted(BASE_DIR.glob("*.csv"))
        if len(csv_files) == 1:
            selected_path = csv_files[0]
            print(f"DATA_PATH not found. Using the only CSV found: {selected_path.name}")
        elif len(csv_files) > 1:
            names = ", ".join(p.name for p in csv_files)
            raise FileNotFoundError(
                f"Could not find {DATA_PATH.name}. CSV files found: {names}\n"
                "Set DATA_PATH near the top of this script to the correct file."
            )
        else:
            raise FileNotFoundError(
                f"Dataset not found: {DATA_PATH}\n"
                "Place the full Kaggle CSV in the same folder as this script, "
                "or update DATA_PATH near the top of the script."
            )
    else:
        selected_path = DATA_PATH

    print(f"\nLoading dataset: {selected_path}")
    df = pd.read_csv(selected_path, low_memory=False)

    # Remove blank columns and common CSV index columns.
    df = df.dropna(axis=1, how="all")
    unnamed = [
        col for col in df.columns
        if str(col).strip().lower().startswith("unnamed")
    ]
    if unnamed:
        df = df.drop(columns=unnamed)

    # Tidy accidental whitespace in column names.
    df.columns = [str(col).strip() for col in df.columns]

    missing = [col for col in EXPECTED_FEATURES + [TARGET] if col not in df.columns]
    if missing:
        raise ValueError(
            "The dataset is missing required columns:\n"
            f"{missing}\n\n"
            f"Columns found: {list(df.columns)}"
        )

    # Keep only the expected fields; ignore any unrelated empty/export columns.
    df = df[EXPECTED_FEATURES + [TARGET]].copy()

    # Convert values to numeric and identify invalid rows.
    for col in EXPECTED_FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna(subset=EXPECTED_FEATURES + [TARGET])
    removed = before - len(df)
    if removed:
        print(f"Removed {removed} rows containing missing/non-numeric values.")

    # Class must be binary: 0 = genuine, 1 = fraudulent.
    classes = set(df[TARGET].unique())
    if not classes.issubset({0, 1}) or len(classes) != 2:
        raise ValueError(
            f"Expected binary Class values 0 and 1, but found: {sorted(classes)}"
        )

    df[TARGET] = df[TARGET].astype(int)
    df = df.drop_duplicates().reset_index(drop=True)

    print(f"Dataset shape after cleaning: {df.shape}")
    print("\nFirst five rows:")
    print(df.head().to_string(index=False))
    print("\nClass distribution:")
    print(df[TARGET].value_counts().rename(index={0: "Genuine (0)", 1: "Fraud (1)"}))
    print("\nClass percentages:")
    print((df[TARGET].value_counts(normalize=True) * 100).round(4))

    return df


# ---------------------------------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------------------

def perform_eda(df):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    counts = df[TARGET].value_counts().sort_index()
    plt.figure(figsize=(7, 5))
    sns.barplot(x=["Genuine (0)", "Fraud (1)"], y=counts.values)
    plt.title("Class Distribution")
    plt.xlabel("Transaction class")
    plt.ylabel("Number of transactions")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_class_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(
        data=df,
        x="Amount",
        hue=TARGET,
        bins=60,
        stat="density",
        common_norm=False,
        element="step",
    )
    plt.title("Transaction Amount Distribution by Class")
    plt.xlabel("Transaction amount")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_amount_distribution.png", dpi=300)
    plt.close()

    # Descriptive statistics and missing-value report.
    df.describe().T.to_csv(OUTPUT_DIR / "descriptive_statistics.csv")
    pd.DataFrame({
        "missing_values": df.isna().sum(),
        "missing_percentage": (df.isna().mean() * 100).round(4),
    }).to_csv(OUTPUT_DIR / "missing_values_report.csv")

    print(f"\nEDA outputs saved in: {OUTPUT_DIR}")


# ---------------------------------------------------------------------------
# 4. PREPARE TRAINING AND TEST DATA
# ---------------------------------------------------------------------------

def prepare_data(df):
    X = df[EXPECTED_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\nTraining set:", X_train.shape)
    print("Testing set:", X_test.shape)
    print("Fraud cases in training set:", int((y_train == 1).sum()))
    print("Fraud cases in testing set:", int((y_test == 1).sum()))

    # Scaling is fitted only on training data through the model pipeline.
    preprocessor = ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), EXPECTED_FEATURES)
        ],
        remainder="drop",
    )

    return X_train, X_test, y_train, y_test, preprocessor


# ---------------------------------------------------------------------------
# 5. DEFINE MACHINE LEARNING MODELS
# ---------------------------------------------------------------------------

def build_models(preprocessor, y_train):
    models = {
        "Logistic Regression": Pipeline(steps=[
            ("preprocessing", preprocessor),
            ("classifier", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                solver="lbfgs",
                random_state=RANDOM_STATE,
            )),
        ]),
        "Random Forest": Pipeline(steps=[
            ("preprocessing", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=RF_TREES,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                min_samples_leaf=2,
            )),
        ]),
    }

    # XGBoost is included as the third comparison model
    try:
        from xgboost import XGBClassifier

        negatives = int((y_train == 0).sum())
        positives = int((y_train == 1).sum())
        imbalance_ratio = negatives / max(positives, 1)

        models["XGBoost"] = Pipeline(steps=[
            ("preprocessing", preprocessor),
            ("classifier", XGBClassifier(
                n_estimators=350,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=imbalance_ratio,
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ])
    except ImportError:
        print(
            "\nXGBoost is not installed. It will be skipped. "
            "Install it with: pip install xgboost"
        )

    return models


# ---------------------------------------------------------------------------
# 6. TRAIN, EVALUATE AND SAVE MODELS
# ---------------------------------------------------------------------------

def train_and_evaluate(models, X_train, X_test, y_train, y_test):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    fitted_models = {}
    probability_results = {}

    for name, model in models.items():
        print("\n" + "=" * 70)
        print(f"Training: {name}")
        print("=" * 70)

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        # ROC-AUC and PR-AUC use predicted probabilities.
        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1-score": f1_score(y_test, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
            "PR-AUC": average_precision_score(y_test, probabilities),
        }
        results.append(metrics)
        fitted_models[name] = model
        probability_results[name] = probabilities

        print(pd.Series(metrics).to_string())
        print("\nClassification report:")
        print(classification_report(
            y_test,
            predictions,
            target_names=["Genuine", "Fraud"],
            zero_division=0,
        ))

        # Confusion matrix for this model.
        cm = confusion_matrix(y_test, predictions)
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Genuine", "Fraud"],
            yticklabels=["Genuine", "Fraud"],
        )
        plt.title(f"Confusion Matrix - {name}")
        plt.xlabel("Predicted label")
        plt.ylabel("Actual label")
        plt.tight_layout()
        safe_name = name.lower().replace(" ", "_")
        plt.savefig(OUTPUT_DIR / f"confusion_matrix_{safe_name}.png", dpi=300)
        plt.close()

        joblib.dump(model, MODEL_DIR / f"{safe_name}.joblib")

    results_df = pd.DataFrame(results).sort_values(
        by="PR-AUC", ascending=False
    ).reset_index(drop=True)
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    print("\n" + "=" * 70)
    print("MODEL COMPARISON (ranked by PR-AUC)")
    print("=" * 70)
    print(results_df.round(4).to_string(index=False))

    # Metric comparison chart.
    plot_metrics = ["Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"]
    chart_df = results_df.set_index("Model")[plot_metrics]
    ax = chart_df.plot(kind="bar", figsize=(12, 6), ylim=(0, 1.05))
    ax.set_title("Machine Learning Model Performance Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.tick_params(axis="x", rotation=0)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison_chart.png", dpi=300)
    plt.close()

    # ROC curves.
    plt.figure(figsize=(8, 6))
    for name, probabilities in probability_results.items():
        RocCurveDisplay.from_predictions(
            y_test, probabilities, name=name, ax=plt.gca()
        )
    plt.title("ROC Curve Comparison")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curve_comparison.png", dpi=300)
    plt.close()

    # Precision-recall curves are especially informative for imbalanced data.
    plt.figure(figsize=(8, 6))
    for name, probabilities in probability_results.items():
        PrecisionRecallDisplay.from_predictions(
            y_test, probabilities, name=name, ax=plt.gca()
        )
    plt.title("Precision-Recall Curve Comparison")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "precision_recall_curve_comparison.png", dpi=300)
    plt.close()

    best_model_name = results_df.iloc[0]["Model"]
    print(f"\nBest model by PR-AUC: {best_model_name}")
    print(
        "Note: PR-AUC is used for ranking because fraud detection is a "
        "highly imbalanced classification problem. Also consider recall, "
        "precision, F1-score and the cost of false positives/false negatives."
    )

    return results_df


# ---------------------------------------------------------------------------
# 7. MAIN PROGRAM
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("CREDIT CARD FRAUD DETECTION - MACHINE LEARNING EXPERIMENT")
    print("=" * 70)

    df = load_dataset()
    perform_eda(df)

    X_train, X_test, y_train, y_test, preprocessor = prepare_data(df)
    models = build_models(preprocessor, y_train)
    results = train_and_evaluate(
        models, X_train, X_test, y_train, y_test
    )

    print("\nExperiment completed.")
    print(f"Results and charts: {OUTPUT_DIR}")
    print(f"Saved models: {MODEL_DIR}")
    print("\nFinal comparison:")
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
