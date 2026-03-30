"""
pipeline.py
-----------
Assembles all components into one callable inference function.

This is the single entry point for both the FastAPI endpoint
and the Streamlit dashboard. Neither needs to know about the
individual components — they just call run_pipeline().

Flow:
  problem_statement
      → preprocessing (clean text)
      → category classifier (TF-IDF + LogReg)
      → domain knowledge override (false DHCP symptom detection)
      → severity predictor (XGBoost)
      → retriever (FAISS similarity search)
      → LLM (Groq - generate remediation)
      → structured result dict

Run standalone test:
    python src/pipeline.py
"""

import os
import sys
import time
import joblib
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sentence_transformers import SentenceTransformer

# Add src/ to path so imports work from any working directory
sys.path.insert(0, os.path.dirname(__file__))

from preprocessing import clean_text
from embeddings    import MODEL_NAME, embed_query
from retriever     import NOCRetriever
from llm           import generate_remediation


# ── Config ────────────────────────────────────────────────────────────
MODELS_DIR        = "models"
CATEGORY_PIPELINE = f"{MODELS_DIR}/category_pipeline.joblib"
SEVERITY_MODEL    = f"{MODELS_DIR}/severity_predictor.joblib"

LOW_CONFIDENCE_THRESHOLD = 0.70


# ── Domain knowledge override rules ──────────────────────────────────
# Strong WAN signal phrases — if these appear alongside DHCP symptoms,
# the WAN category takes priority regardless of classifier output.
# This mirrors the heuristic a senior engineer applies instantly.
_WAN_OVERRIDE_PHRASES = [
    "isolated from network",
    "network isolation",
    "wan link down",
    "internet blip",
    "internet fluctuation",
    "bgp",
    "fiber cut",
    "isp failure",
    "circuit down",
    "mpls",
]

_DHCP_SYMPTOM_PHRASES = [
    "ips not getting assigned",
    "ip not getting assigned",
    "169.254",
    "apipa",
    "dhcp not assigning",
    "no ip address",
]


class NOCPipeline:
    """
    Loads all models once at startup and holds them in memory.
    All subsequent calls reuse the loaded models — no disk I/O
    per request.

    Usage:
        pipeline = NOCPipeline()
        result   = pipeline.run(problem_statement, location, process)
    """

    def __init__(self):
        print("Initialising NOC-GPT pipeline...")
        t0 = time.time()

        # ML models
        print("  Loading category classifier...")
        self.cat_pipeline = joblib.load(CATEGORY_PIPELINE)

        print("  Loading severity predictor...")
        sev_bundle        = joblib.load(SEVERITY_MODEL)
        self.sev_model    = sev_bundle["model"]
        self.sev_map      = sev_bundle["sev_map"]
        self.sev_rmap     = sev_bundle["sev_rmap"]

        # Embedding model (shared between pipeline and retriever)
        print("  Loading embedding model...")
        self.embed_model  = SentenceTransformer(MODEL_NAME)

        # Retriever (loads FAISS index + metadata)
        print("  Loading retriever...")
        self.retriever    = NOCRetriever()

        elapsed = time.time() - t0
        print(f"Pipeline ready in {elapsed:.1f}s\n")

    def _apply_category_override(
        self,
        clean_problem: str,
        predicted_cat: str,
        confidence: float,
    ) -> tuple[str, float]:
        """
        Post-processing rule: if the problem statement contains both
        a DHCP symptom phrase AND a WAN signal phrase, override the
        classifier and return WAN/Circuit & ISP Failure.

        Why this is valid engineering:
          The classifier learned from synthetic data where "IPs not
          assigned" always appeared in DHCP incidents. In reality,
          DHCP failures are a common FALSE symptom of WAN outages —
          when the WAN link is down, advisors cannot reach the DHCP
          server upstream. A senior engineer knows this pattern
          immediately. We encode it as a rule.

          This is domain knowledge injection — a standard technique
          in production ML systems where known edge cases are handled
          explicitly rather than hoping the model learns them.
        """
        text = clean_problem.lower()

        has_wan_signal   = any(p in text for p in _WAN_OVERRIDE_PHRASES)
        has_dhcp_symptom = any(p in text for p in _DHCP_SYMPTOM_PHRASES)

        if has_dhcp_symptom and has_wan_signal:
            print(f"  [Override] DHCP symptom + WAN signal detected "
                  f"→ WAN/Circuit & ISP Failure")
            return "WAN/Circuit & ISP Failure", max(confidence, 0.72)

        return predicted_cat, confidence

    def _predict_category(self, clean_problem: str) -> tuple[str, float, list]:
        """
        Run TF-IDF + Logistic Regression.
        Returns (top_category, confidence, all_proba_pairs).
        """
        proba  = self.cat_pipeline.predict_proba([clean_problem])[0]
        labels = self.cat_pipeline.classes_
        top_i  = int(np.argmax(proba))

        top_cat    = labels[top_i]
        confidence = float(proba[top_i])

        # All categories sorted by probability descending
        all_proba = sorted(
            zip(labels, proba.tolist()),
            key=lambda x: x[1], reverse=True
        )
        return top_cat, confidence, all_proba

    def _predict_severity(
        self,
        clean_problem: str,
        location_code: int = 0,
        client_code: int   = 0,
        hour: int          = 12,
        is_night: int      = 0,
    ) -> tuple[str, float]:
        """
        Run XGBoost severity predictor.
        Returns (severity_label, confidence).
        """
        tfidf_vec     = self.cat_pipeline.named_steps["tfidf"]
        text_features = tfidf_vec.transform([clean_problem])
        structured    = np.array([[location_code, client_code,
                                   hour, is_night]])
        X = hstack([text_features, csr_matrix(structured)])

        proba = self.sev_model.predict_proba(X)[0]
        top_i = int(np.argmax(proba))
        label = self.sev_rmap[top_i]
        conf  = float(proba[top_i])
        return label, conf

    def run(
        self,
        problem_statement: str,
        location:  str = "",
        process:   str = "",
        client:    str = "",
        hour:      int = 12,
        is_night:  int = 0,
        top_k:     int = 3,
        stream_llm: bool = False,
    ) -> dict:
        """
        Full inference pipeline. Returns a structured result dict
        consumed by both the API and the dashboard.

        Args:
            problem_statement  Raw incident text from engineer
            location           Site name (for display)
            process            Client process name (for display)
            client             Client name (for severity features)
            hour               Hour of day 0-23 (for severity features)
            is_night           1 if between 10pm-6am
            top_k              Number of similar incidents to retrieve
            stream_llm         Stream LLM tokens to stdout

        Returns dict with keys:
            problem_statement, clean_problem,
            predicted_category, category_confidence, category_proba,
            predicted_severity, severity_confidence,
            similar_incidents,
            llm_response, llm_fallback, llm_error,
            latency_ms, model_version
        """
        t_start = time.time()

        # ── Step 1: Clean text ────────────────────────────────────
        clean = clean_text(problem_statement)

        # ── Step 2: Predict category ──────────────────────────────
        pred_cat, cat_conf, cat_proba = self._predict_category(clean)

        # ── Step 3: Domain knowledge override ─────────────────────
        # Catches the false DHCP symptom pattern in WAN outages
        pred_cat, cat_conf = self._apply_category_override(
            clean, pred_cat, cat_conf
        )

        # Second-best category for low-confidence fallback retrieval
        fallback_cat = cat_proba[1][0] if len(cat_proba) > 1 else None

        # ── Step 4: Predict severity ──────────────────────────────
        pred_sev, sev_conf = self._predict_severity(
            clean_problem=clean,
            hour=hour,
            is_night=is_night,
        )

        # ── Step 5: Retrieve similar incidents ────────────────────
        similar = self.retriever.search_with_fallback(
            query=problem_statement,
            primary_category=pred_cat,
            fallback_category=fallback_cat,
            top_k=top_k,
            confidence=cat_conf,
        )

        # ── Step 6: Generate LLM remediation ─────────────────────
        llm_result = generate_remediation(
            problem_statement=problem_statement,
            predicted_category=pred_cat,
            category_confidence=cat_conf,
            predicted_severity=pred_sev,
            severity_confidence=sev_conf,
            similar_incidents=similar,
            location=location,
            process=process,
            stream=stream_llm,
        )

        latency_ms = round((time.time() - t_start) * 1000)

        return {
            # Input
            "problem_statement":   problem_statement,
            "clean_problem":       clean,

            # ML predictions
            "predicted_category":  pred_cat,
            "category_confidence": round(cat_conf, 4),
            "category_proba":      [(c, round(p, 4))
                                    for c, p in cat_proba[:5]],

            "predicted_severity":  pred_sev,
            "severity_confidence": round(sev_conf, 4),

            # Retrieved incidents
            "similar_incidents":   similar,

            # LLM output
            "llm_response":        llm_result["response"],
            "llm_fallback":        llm_result["fallback"],
            "llm_error":           llm_result["error"],

            # Metadata
            "latency_ms":          latency_ms,
            "model_version":       "1.0.0",
        }


# ── Singleton for API reuse ───────────────────────────────────────────
_pipeline_instance = None

def get_pipeline() -> NOCPipeline:
    """
    Returns a singleton pipeline instance.
    FastAPI calls this via Depends() so models load once at startup
    and are reused for every subsequent request.
    """
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = NOCPipeline()
    return _pipeline_instance


if __name__ == "__main__":
    print("=" * 55)
    print("NOC-GPT  |  Full Pipeline Test")
    print("=" * 55)

    pipeline = NOCPipeline()

    test_cases = [
        {
            "label":             "WAN isolation — Gurgaon 398",
            "problem_statement": "Advisors are isolated from Network and IPs not getting assigned to systems at Gurgaon 398 for Amazon process",
            "location":          "Gurgaon 398 (Delhi NCR)",
            "process":           "Amazon",
            "is_night":          1,
            "hour":              3,
        },
        {
            "label":             "Zscaler auth failure — Malad",
            "problem_statement": "Unable to connect Zscaler at Malad for HP advisors, authentication error observed",
            "location":          "Malad (Mumbai)",
            "process":           "HP",
            "is_night":          0,
            "hour":              14,
        },
        {
            "label":             "Avaya blank call — Noida",
            "problem_statement": "Advisors experiencing blank call issue on Avaya hardphone at Noida for Flipkart process",
            "location":          "Noida (Delhi NCR)",
            "process":           "Flipkart",
            "is_night":          0,
            "hour":              10,
        },
    ]

    for tc in test_cases:
        print(f"\n{'='*55}")
        print(f"TEST: {tc['label']}")
        print(f"{'='*55}")

        result = pipeline.run(
            problem_statement=tc["problem_statement"],
            location=tc["location"],
            process=tc["process"],
            hour=tc["hour"],
            is_night=tc["is_night"],
            stream_llm=False,
        )

        print(f"Category  : {result['predicted_category']} "
              f"({result['category_confidence']:.0%})")
        print(f"Severity  : {result['predicted_severity']} "
              f"({result['severity_confidence']:.0%})")
        print(f"Incidents : {len(result['similar_incidents'])} retrieved")
        for inc in result['similar_incidents']:
            print(f"  {inc['incident_id']} | "
                  f"{inc['similarity_pct']} | "
                  f"{inc['location']}")
        print(f"LLM       : {'fallback' if result['llm_fallback'] else 'OK'}")
        print(f"Latency   : {result['latency_ms']}ms")
        print(f"\nRemediation preview (first 300 chars):")
        print(f"  {result['llm_response'][:300]}...")

    print(f"\n{'='*55}")
    print("=== Pipeline test complete ===")
    print("Next: uvicorn api.main:app --reload --port 8000")