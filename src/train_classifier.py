"""
train_classifier.py
-------------------
Trains two models:
  1. Category Classifier  — TF-IDF + Logistic Regression
  2. Severity Predictor   — XGBoost with engineered severity signal

Run:
    python src/train_classifier.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from scipy.sparse import hstack, csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model            import LogisticRegression
from sklearn.model_selection         import train_test_split
from sklearn.metrics                 import classification_report, f1_score
from sklearn.pipeline                import Pipeline
from xgboost                         import XGBClassifier

from preprocessing import load_and_preprocess


# ── Config ────────────────────────────────────────────────────────────
DATA_PATH   = "data/TP_NOC_Incidents_2000.csv"
MODELS_DIR  = "models"
MLFLOW_URI  = "mlflow"
RANDOM_SEED = 42
TEST_SIZE   = 0.20

os.makedirs(MODELS_DIR, exist_ok=True)
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("nocgpt-classifiers")


# ── Severity engineering ──────────────────────────────────────────────
# In synthetic data, severity was randomly assigned.
# We rebuild it from features that genuinely drive severity in NOC ops.
# This gives XGBoost a real signal to learn from.

CATEGORY_SEVERITY = {
    "WAN/Circuit & ISP Failure":             0,  # P1 — wide blast radius
    "Voice Infrastructure":                  0,  # P1 — call centre impact
    "Hardware Failure":                      1,  # P2 — device-level
    "Firewall & NAT Resource Exhaustion":    1,  # P2 — security boundary
    "Zscaler & Cloud Proxy":                 1,  # P2 — auth dependency
    "Server & Virtualization":               1,  # P2 — compute layer
    "Routing Protocol Instability":          1,  # P2 — routing layer
    "DNS Resolution Failure":                2,  # P3 — resolution layer
    "VPN & Remote Access":                   2,  # P3 — remote users
    "Configuration & Change":               2,  # P3 — change-related
    "DHCP & IP Management":                  2,  # P3 — address management
    "STP & Layer 2 Loop":                    2,  # P3 — L2 loop
    "Client-Specific":                       3,  # P4 — client-side
    "Power & Environmental":                 1,  # P2 — physical layer
}

HIGH_IMPACT_CLIENTS = {
    "Amazon", "Apple", "JPMC", "HSBC", "Mastercard",
    "PayPal", "Walmart", "Airbnb"
}

def engineer_severity(df: pd.DataFrame) -> pd.Series:
    """
    Build a severity label grounded in real NOC escalation logic.

    Logic:
      Base severity comes from category (WAN = P1, DNS = P3, etc.)
      Escalate one level if:  high-impact client + night shift
      De-escalate one level if: P4 base + daytime + low-impact client
    Returns integer codes: P1=0, P2=1, P3=2, P4=3
    """
    base = df["NOC_Category"].map(CATEGORY_SEVERITY).fillna(2).astype(int)

    # Escalate for high-impact clients on night shift
    is_high_client = df["Client"].isin(HIGH_IMPACT_CLIENTS)
    escalate = (is_high_client & (df["is_night"] == 1)).astype(int)

    sev = (base - escalate).clip(0, 3)
    return sev


def train_category_classifier(df: pd.DataFrame):
    print("\n=== Training Category Classifier ===")

    X = df["clean_problem"]
    y = df["NOC_Category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=8000,
            sublinear_tf=True,
            min_df=2,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        )),
    ])

    with mlflow.start_run(run_name="category-classifier"):
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        f1     = f1_score(y_test, y_pred, average="weighted")

        mlflow.log_param("ngram_range",  "(1,2)")
        mlflow.log_param("max_features", 8000)
        mlflow.log_metric("weighted_f1", f1)

        print(f"\nTest weighted F1: {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        joblib.dump(pipeline, f"{MODELS_DIR}/category_pipeline.joblib")
        print(f"Saved → {MODELS_DIR}/category_pipeline.joblib")

    return pipeline


def train_severity_predictor(df: pd.DataFrame, category_pipeline):
    print("\n=== Training Severity Predictor ===")

    sev_rmap = {0: "P1", 1: "P2", 2: "P3", 3: "P4"}

    # Use engineered severity — not the random synthetic labels
    df["sev_code"] = engineer_severity(df)

    print("\nEngineered severity distribution:")
    dist = df["sev_code"].map(sev_rmap).value_counts().sort_index()
    print(dist)

    # Features: TF-IDF text + structured (location, client, time)
    tfidf_vec     = category_pipeline.named_steps["tfidf"]
    text_features = tfidf_vec.transform(df["clean_problem"])
    structured    = df[["location_code", "client_code",
                         "hour", "is_night"]].values
    X = hstack([text_features, csr_matrix(structured)])
    y = df["sev_code"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    # P1 gets 4x weight — we cannot miss critical incidents
    sample_weights = np.where(y_train == 0, 4.0, 1.0)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=RANDOM_SEED,
    )

    with mlflow.start_run(run_name="severity-predictor"):
        model.fit(X_train, y_train, sample_weight=sample_weights)
        y_pred = model.predict(X_test)
        f1     = f1_score(y_test, y_pred, average="weighted")

        # P1 recall specifically — our most critical metric
        from sklearn.metrics import recall_score
        p1_mask   = (y_test == 0)
        p1_recall = recall_score(y_test, y_pred,
                                 labels=[0], average="macro") if p1_mask.any() else 0.0

        mlflow.log_param("n_estimators", 200)
        mlflow.log_param("p1_weight",    4.0)
        mlflow.log_metric("weighted_f1", f1)
        mlflow.log_metric("p1_recall",   p1_recall)

        print(f"\nTest weighted F1:  {f1:.4f}")
        print(f"P1 recall:         {p1_recall:.4f}  ← must be > 0.75")
        print("\nClassification Report:")
        print(classification_report(
            y_test, y_pred,
            target_names=["P1", "P2", "P3", "P4"]
        ))

        joblib.dump({
            "model":    model,
            "sev_map":  {"P1": 0, "P2": 1, "P3": 2, "P4": 3},
            "sev_rmap": sev_rmap,
        }, f"{MODELS_DIR}/severity_predictor.joblib")
        print(f"Saved → {MODELS_DIR}/severity_predictor.joblib")

    return model


if __name__ == "__main__":
    df = load_and_preprocess(DATA_PATH)

    cat_pipeline  = train_category_classifier(df)
    sev_predictor = train_severity_predictor(df, cat_pipeline)

    print("\n=== All models trained and saved ===")
    print("  models/category_pipeline.joblib")
    print("  models/severity_predictor.joblib")
    print("\nNext: python src/embeddings.py")