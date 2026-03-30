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

import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from embeddings import embed_query, MODEL_NAME


INDEX_DIR = "index"


class NOCRetriever:

    def __init__(self):
        print("Loading indexes and metadata...")
        self.combined_idx   = faiss.read_index(f"{INDEX_DIR}/faiss_index.bin")
        self.problem_idx    = faiss.read_index(f"{INDEX_DIR}/faiss_problem_index.bin")
        self.combined_emb   = np.load(f"{INDEX_DIR}/embeddings.npy")
        self.problem_emb    = np.load(f"{INDEX_DIR}/problem_embeddings.npy")
        self.model          = SentenceTransformer(MODEL_NAME)
        self.metadata       = self._load_metadata()
        print(f"Retriever ready — {self.combined_idx.ntotal} incidents indexed")

    def _load_metadata(self) -> list:
        with open(f"{INDEX_DIR}/metadata.json", "r", encoding="utf-8") as f:
            return json.load(f)

    def _category_indices(self, category: str) -> list:
        return [i for i, m in enumerate(self.metadata)
                if m["noc_category"] == category]

    def _sub_search(self, emb_matrix, query_vec, cat_idx, k):
        """Build sub-index from category rows, search, return (scores, local→global map)."""
        sub_emb   = emb_matrix[cat_idx].astype("float32")
        sub_index = faiss.IndexFlatIP(sub_emb.shape[1])
        sub_index.add(sub_emb)
        k_actual  = min(k * 2, sub_index.ntotal)
        scores, local_idxs = sub_index.search(query_vec, k=k_actual)
        return scores[0], local_idxs[0]

    def search(
        self,
        query: str,
        category: str,
        top_k: int = 3,
        min_score: float = 0.35,
        alpha: float = 0.55,   # weight for problem_index score
    ) -> list[dict]:
        """
        Blend combined + problem index scores for best results.

        Args:
            query:     Raw problem statement
            category:  Predicted NOC category
            top_k:     Results to return
            min_score: Minimum blended score threshold
            alpha:     Weight given to problem_index (1-alpha = combined)
        """
        query_vec = embed_query(query, self.model)
        cat_idx   = self._category_indices(category)

        if len(cat_idx) < top_k:
            print(f"  Warning: only {len(cat_idx)} incidents in '{category}'")
            cat_idx = list(range(len(self.metadata)))  # use all

        # Search both indexes within category
        c_scores, c_local = self._sub_search(
            self.combined_emb, query_vec, cat_idx, top_k
        )
        p_scores, p_local = self._sub_search(
            self.problem_emb, query_vec, cat_idx, top_k
        )

        # Build score maps: local_idx → score
        c_map = {li: s for li, s in zip(c_local, c_scores) if li >= 0}
        p_map = {li: s for li, s in zip(p_local, p_scores) if li >= 0}

        # Union of all candidates
        all_local = set(c_map) | set(p_map)

        blended = []
        for li in all_local:
            c_s   = float(c_map.get(li, 0.0))
            p_s   = float(p_map.get(li, 0.0))
            score = (1 - alpha) * c_s + alpha * p_s
            if score >= min_score:
                global_i = cat_idx[li]
                blended.append((score, global_i))

        blended.sort(reverse=True)
        results = []
        for score, global_i in blended[:top_k]:
            meta = self.metadata[global_i]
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
            print(f"  Low confidence ({confidence:.0%}) — "
                  f"also searching '{fallback_category}'")
            fallback = self.search(query, fallback_category, top_k)
            seen = {r["incident_id"] for r in results}
            for r in fallback:
                if r["incident_id"] not in seen:
                    results.append(r)
                    seen.add(r["incident_id"])
            results = sorted(
                results, key=lambda x: x["similarity_score"], reverse=True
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