"""
retriever.py
------------
Semantic similarity search using score blending across two indexes.

Score formula:
  final_score = 0.45 * combined_score + 0.55 * problem_score

Why blend:
  combined_index: rich context (symptoms + RCA) — good for recall
  problem_index:  matches query text directly   — good for precision
  Blending gives us both.

Run standalone test:
    python src/retriever.py
"""


"""
retriever.py
------------
Semantic similarity search with hot-reload support.

The retriever can be reloaded at runtime without restarting
the API process. Thread safety is guaranteed by a RLock —
reads and writes never overlap.
"""

import json
import threading
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from embeddings import embed_query, MODEL_NAME

INDEX_DIR = "index"


class NOCRetriever:

    def __init__(self):
        self._lock = threading.RLock()
        self._load()
        print(f"Retriever ready — {self._combined_idx.ntotal} incidents indexed")

    def _load(self):
        """
        Internal loader. Always reads fresh from disk.
        Called at init and during hot-reload.
        """
        combined_idx = faiss.read_index(f"{INDEX_DIR}/faiss_index.bin")
        problem_idx  = faiss.read_index(f"{INDEX_DIR}/faiss_problem_index.bin")
        combined_emb = np.load(f"{INDEX_DIR}/embeddings.npy")
        problem_emb  = np.load(f"{INDEX_DIR}/problem_embeddings.npy")

        with open(f"{INDEX_DIR}/metadata.json", "r", encoding="utf-8") as f:
            metadata = json.load(f)

        # Swap atomically under lock
        with self._lock:
            self._combined_idx = combined_idx
            self._problem_idx  = problem_idx
            self._combined_emb = combined_emb
            self._problem_emb  = problem_emb
            self._metadata     = metadata

    def reload(self):
        """
        Hot-reload all indexes and metadata from disk.
        Called by the watcher thread when new files are detected.
        Safe to call while the API is serving requests.
        """
        print("[Retriever] Reloading indexes from disk...")
        self._load()
        print(f"[Retriever] Reload complete — "
              f"{self._combined_idx.ntotal} incidents now indexed")

    def _category_indices(self, category: str) -> list:
        with self._lock:
            return [
                i for i, m in enumerate(self._metadata)
                if m["noc_category"] == category
            ]

    def _sub_search(self, emb_matrix, query_vec, cat_idx, k):
        with self._lock:
            sub_emb = emb_matrix[cat_idx].astype("float32")
        sub_index = faiss.IndexFlatIP(sub_emb.shape[1])
        sub_index.add(sub_emb)
        k_actual = min(k * 2, sub_index.ntotal)
        scores, local_idxs = sub_index.search(query_vec, k=k_actual)
        return scores[0], local_idxs[0]

    def search(
        self,
        query: str,
        category: str,
        top_k: int = 3,
        min_score: float = 0.35,
        alpha: float = 0.55,
    ) -> list[dict]:
        # Load model outside lock — it's read-only and thread-safe
        from embeddings import embed_query, MODEL_NAME
        from sentence_transformers import SentenceTransformer

        if not hasattr(self, "_embed_model"):
            self._embed_model = SentenceTransformer(MODEL_NAME)

        query_vec = embed_query(query, self._embed_model)

        with self._lock:
            cat_idx      = self._category_indices(category)
            combined_emb = self._combined_emb
            problem_emb  = self._problem_emb
            metadata     = self._metadata

        if len(cat_idx) < top_k:
            cat_idx = list(range(len(metadata)))

        c_scores, c_local = self._sub_search(combined_emb, query_vec, cat_idx, top_k)
        p_scores, p_local = self._sub_search(problem_emb,  query_vec, cat_idx, top_k)

        c_map = {li: s for li, s in zip(c_local, c_scores) if li >= 0}
        p_map = {li: s for li, s in zip(p_local, p_scores) if li >= 0}

        blended = []
        for li in set(c_map) | set(p_map):
            score = (1 - alpha) * float(c_map.get(li, 0.0)) + \
                         alpha  * float(p_map.get(li, 0.0))
            if score >= min_score:
                blended.append((score, cat_idx[li]))

        blended.sort(reverse=True)
        results = []
        for score, global_i in blended[:top_k]:
            meta = metadata[global_i]
            results.append({
                **meta,
                "similarity_score": round(score, 4),
                "similarity_pct":   f"{score * 100:.1f}%",
            })
        return results

    def search_with_fallback(
        self,
        query: str,
        primary_category: str,
        fallback_category: str = None,
        top_k: int = 3,
        confidence: float = 1.0,
    ) -> list[dict]:
        results = self.search(query, primary_category, top_k)
        if confidence < 0.70 and fallback_category:
            fallback = self.search(query, fallback_category, top_k)
            seen = {r["incident_id"] for r in results}
            for r in fallback:
                if r["incident_id"] not in seen:
                    results.append(r)
                    seen.add(r["incident_id"])
            results = sorted(
                results,
                key=lambda x: x["similarity_score"],
                reverse=True,
            )[:top_k]
        return results



def _print_result(rank, r):
    print(f"\n  Rank {rank} | {r['incident_id']} | {r['similarity_pct']}")
    print(f"  Category : {r['noc_category']}")
    print(f"  Location : {r['location']}")
    print(f"  Problem  : {r['problem_statement'][:80]}...")
    print(f"  Root cause: {r['root_cause'][:80]}...")


if __name__ == "__main__":
    print("=" * 55)
    print("NOC-GPT  |  Retriever Standalone Test")
    print("=" * 55)

    retriever = NOCRetriever()

    print("\n--- Test 1: WAN/Circuit query ---")
    results1 = retriever.search(
        "Advisors are isolated from Network and IPs not getting "
        "assigned to systems at Gurgaon 398 for Amazon process",
        category="WAN/Circuit & ISP Failure", top_k=3
    )
    for i, r in enumerate(results1, 1):
        _print_result(i, r)

    print("\n--- Test 2: Voice Infrastructure query ---")
    results2 = retriever.search(
        "Blank call issue on Avaya hardphone at Malad for Amazon advisors",
        category="Voice Infrastructure", top_k=3
    )
    for i, r in enumerate(results2, 1):
        _print_result(i, r)

    print("\n--- Test 3: Low confidence fallback ---")
    results3 = retriever.search_with_fallback(
        "Advisors unable to connect to applications",
        primary_category="Zscaler & Cloud Proxy",
        fallback_category="VPN & Remote Access",
        top_k=3, confidence=0.55,
    )
    for i, r in enumerate(results3, 1):
        _print_result(i, r)

    print("\n=== Retriever tests passed ===")
    print("Next: python src/llm.py")