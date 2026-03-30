"""
embeddings.py
-------------
Embeds all incidents and builds two FAISS indexes:
  1. combined_index  — problem + symptoms + RCA (rich context for storage)
  2. problem_index   — problem statement only (closer to query-time text)

At search time we blend scores from both indexes.
This bridges the semantic gap between a short query and a
full incident record.

Run offline phase:
    python src/embeddings.py
"""

import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from preprocessing import load_and_preprocess


# ── Config ────────────────────────────────────────────────────────────
DATA_PATH  = "data/TP_NOC_Incidents_2000.csv"
INDEX_DIR  = "index"
MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 64
EMBED_DIM  = 384

os.makedirs(INDEX_DIR, exist_ok=True)


def get_embedding_model() -> SentenceTransformer:
    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    print(f"Model loaded — embedding dim: {model.get_sentence_embedding_dimension()}")
    return model


def encode(model: SentenceTransformer, texts: list, label: str) -> np.ndarray:
    print(f"\nEmbedding {len(texts)} {label} in batches of {BATCH_SIZE}...")
    vecs = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    print(f"{label} shape: {vecs.shape}")
    return vecs.astype("float32")


def build_index(embeddings: np.ndarray, label: str) -> faiss.Index:
    print(f"Building {label} FAISS index — {len(embeddings)} vectors")
    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(embeddings)
    print(f"Index ready — {index.ntotal} vectors")
    return index


def save_metadata(df) -> list:
    metadata = []
    for _, row in df.iterrows():
        metadata.append({
            "incident_id":        str(row["Incident_ID"]),
            "problem_statement":  str(row["Problem_Statement"]),
            "location":           str(row["Location"]),
            "process":            str(row["Process"]),
            "client":             str(row["Client"]),
            "severity":           str(row["Severity"]),
            "noc_category":       str(row["NOC_Category"]),
            "root_cause":         str(row["Root_Cause"]),
            "remediation_steps":  str(row["Remediation_Steps"]),
            "technical_symptoms": str(row["Technical_Symptoms"]),
        })
    path = f"{INDEX_DIR}/metadata.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"Saved metadata → {path}  ({len(metadata)} records)")
    return metadata


def embed_query(query: str, model: SentenceTransformer) -> np.ndarray:
    """
    Embed a single query at inference time.
    Must use same model + normalisation as offline phase.
    """
    vec = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return vec.astype("float32")


def run_offline_indexing():
    print("=" * 55)
    print("NOC-GPT  |  Offline Embedding + Indexing Pipeline")
    print("=" * 55)

    df    = load_and_preprocess(DATA_PATH)
    model = get_embedding_model()

    # ── Two embedding sets ────────────────────────────────────────
    # combined: problem + symptoms + RCA  (rich, for stored incidents)
    # problem:  problem statement only    (matches query-time text)
    combined_emb = encode(model, df["combined_text"].tolist(), "combined_text")
    problem_emb  = encode(model, df["clean_problem"].tolist(),  "clean_problem")

    # ── Build and save both indexes ───────────────────────────────
    combined_idx = build_index(combined_emb, "combined")
    problem_idx  = build_index(problem_emb,  "problem")

    faiss.write_index(combined_idx, f"{INDEX_DIR}/faiss_index.bin")
    faiss.write_index(problem_idx,  f"{INDEX_DIR}/faiss_problem_index.bin")
    np.save(f"{INDEX_DIR}/embeddings.npy",         combined_emb)
    np.save(f"{INDEX_DIR}/problem_embeddings.npy", problem_emb)

    print(f"\nSaved → index/faiss_index.bin")
    print(f"Saved → index/faiss_problem_index.bin")
    print(f"Saved → index/embeddings.npy")
    print(f"Saved → index/problem_embeddings.npy")

    # ── Metadata ──────────────────────────────────────────────────
    save_metadata(df)

    # ── Sanity check ──────────────────────────────────────────────
    print("\n--- Sanity check (combined index) ---")
    scores, idxs = combined_idx.search(combined_emb[0:1], k=3)
    for rank, (i, s) in enumerate(zip(idxs[0], scores[0]), 1):
        print(f"  Rank {rank}: {df.iloc[i]['Incident_ID']} | "
              f"{df.iloc[i]['NOC_Category']} | score={s:.4f}")

    print("\n--- Sanity check (problem index) ---")
    scores, idxs = problem_idx.search(problem_emb[0:1], k=3)
    for rank, (i, s) in enumerate(zip(idxs[0], scores[0]), 1):
        print(f"  Rank {rank}: {df.iloc[i]['Incident_ID']} | "
              f"{df.iloc[i]['NOC_Category']} | score={s:.4f}")

    print("\n=== Offline indexing complete ===")
    print("Next: python src/retriever.py")


if __name__ == "__main__":
    run_offline_indexing()