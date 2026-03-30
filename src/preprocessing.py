"""
preprocessing.py
----------------
Cleans and prepares raw incident text for ML feature extraction.

Why this exists as a separate module:
  - The same cleaning logic must run identically at training time
    and at inference time. If we inline it in the training script,
    we risk subtle differences that silently break predictions.
  - Centralising it here means one change fixes both paths.
"""

import re
import pandas as pd


# ── Abbreviation expansion ────────────────────────────────────────────
# NOC engineers write shorthand. The model needs full words.
ABBREV_MAP = {
    r"\badvs\b":    "advisors",
    r"\badv\b":     "advisor",
    r"\bloc\b":     "location",
    r"\bsvc\b":     "service",
    r"\bconn\b":    "connection",
    r"\bdisconn\b": "disconnection",
    r"\bint\b":     "intermittent",
    r"\bnet\b":     "network",
    r"\binfra\b":   "infrastructure",
    r"\bconfig\b":  "configuration",
    r"\bauth\b":    "authentication",
    r"\bvpn\b":     "vpn",
    r"\bdhcp\b":    "dhcp",
    r"\bdns\b":     "dns",
    r"\bwan\b":     "wan",
    r"\blan\b":     "lan",
    r"\bisp\b":     "isp",
    r"\bbgp\b":     "bgp",
}


def expand_abbreviations(text: str) -> str:
    """Replace known shorthand with full words before vectorisation."""
    text = text.lower()
    for pattern, replacement in ABBREV_MAP.items():
        text = re.sub(pattern, replacement, text)
    return text


def clean_text(text: str) -> str:
    """
    Core cleaning pipeline for a single incident text field.

    Steps:
      1. Lowercase everything
      2. Expand domain abbreviations
      3. Remove special characters except spaces and hyphens
      4. Collapse multiple whitespace into single space
      5. Strip leading/trailing whitespace
    """
    if not isinstance(text, str):
        return ""

    text = expand_abbreviations(text)
    # Keep letters, numbers, spaces, hyphens — strip everything else
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_combined_text(row: pd.Series) -> str:
    """
    Combines Problem_Statement + Technical_Symptoms + Root_Cause into
    one text block for embedding.

    Why combine all three:
      At query time we only have the problem statement.
      But we want to retrieve incidents whose FULL context matches,
      not just their surface description. Embedding the full incident
      text means a vague query can still surface a relevant incident
      by matching on its root cause or symptom pattern.
    """
    parts = [
        str(row.get("Problem_Statement", "")),
        str(row.get("Technical_Symptoms", "")),
        str(row.get("Root_Cause", "")),
    ]
    combined = " ".join(p for p in parts if p and p != "nan")
    return clean_text(combined)


def load_and_preprocess(csv_path: str) -> pd.DataFrame:
    """
    Load the raw CSV and return a clean DataFrame ready for training.

    Adds columns:
      clean_problem   - cleaned Problem_Statement only (for classifier)
      combined_text   - problem + symptoms + RCA (for embeddings)
    """
    df = pd.read_csv(csv_path)

    print(f"Loaded {len(df)} incidents")
    print(f"Columns: {list(df.columns)}")
    print(f"\nCategory distribution:\n{df['NOC_Category'].value_counts()}")
    print(f"\nSeverity distribution:\n{df['Severity'].value_counts()}")

    # Drop Undetermined RCAs from training data — they carry no signal
    before = len(df)
    df = df[df["NOC_Category"] != "Undetermined"].reset_index(drop=True)
    print(f"\nDropped {before - len(df)} Undetermined rows → {len(df)} training samples")

    # Build cleaned text columns
    df["clean_problem"]  = df["Problem_Statement"].apply(clean_text)
    df["combined_text"]  = df.apply(build_combined_text, axis=1)

    # Encode location and client as simple integer codes for XGBoost
    df["location_code"] = df["Location"].astype("category").cat.codes
    df["client_code"]   = df["Client"].astype("category").cat.codes

    # Extract hour from timestamp — NOC engineers know that night-shift
    # incidents have different severity patterns
    df["Reported_Time"] = pd.to_datetime(df["Reported_Time"], format="mixed")
    df["hour"]          = df["Reported_Time"].dt.hour
    df["is_night"]      = ((df["hour"] >= 22) | (df["hour"] <= 6)).astype(int)

    return df


if __name__ == "__main__":
    # Quick sanity check — run this file directly to verify it works
    df = load_and_preprocess("data/TP_NOC_Incidents_2000.csv")
    print(f"\nFirst clean_problem:\n  {df['clean_problem'].iloc[0]}")
    print(f"\nFirst combined_text (truncated):\n  {df['combined_text'].iloc[0][:120]}...")
    print("\nPreprocessing OK")