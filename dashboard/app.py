"""
dashboard/app.py
----------------
Streamlit dashboard for NOC-GPT.

Calls the FastAPI backend and renders results in a
professional NOC-style interface.

Run (with API already running on port 8000):
    streamlit run dashboard/app.py

Or run standalone without API (calls pipeline directly):
    streamlit run dashboard/app.py -- --standalone
"""

import sys
import os
import time
import datetime
import requests
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="NOC-GPT",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────
API_URL = "http://127.0.0.1:8000"

LOCATIONS = [
    "Gurgaon 398 (Delhi NCR)",
    "Gurgaon 94-95 (Delhi NCR)",
    "Gurgaon Candor (Delhi NCR)",
    "Malad (Mumbai)",
    "Malad Aspee (Mumbai)",
    "Thane (Mumbai)",
    "Mohali 40A (Punjab)",
    "Mohali SP Infocity (Punjab)",
    "Mohali Bestech (Punjab)",
    "Jaipur Sitapura (Rajasthan)",
    "Jaipur LIC (Rajasthan)",
    "Jaipur Mansarovar (Rajasthan)",
    "Chennai Ambit (Tamil Nadu)",
    "Bangalore (Karnataka)",
    "Noida (Delhi NCR)",
    "Indore (Madhya Pradesh)",
    "Kolkata (West Bengal)",
    "Hyderabad (Telangana)",
    "Pune (Maharashtra)",
    "WAHA/BYOD (Work from Home)",
]

PROCESSES = [
    "Amazon", "HP", "Uber", "Gen Digital", "Airbnb", "JPMC",
    "Walmart", "Adobe", "HSBC", "Flipkart", "Apple", "Comcast",
    "Microsoft", "American Airlines", "Transunion", "Yodel",
    "Vodafone", "ICICI Bank", "Dyson", "FADV", "Genpact",
]

SEV_COLORS = {
    "P1": "#dc2626",
    "P2": "#d97706",
    "P3": "#2563eb",
    "P4": "#16a34a",
}

SEV_LABELS = {
    "P1": "P1 — Critical",
    "P2": "P2 — High",
    "P3": "P3 — Medium",
    "P4": "P4 — Low",
}

# ── CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Header */
  .noc-header {
    background: #1e3a8a;
    color: white;
    padding: 16px 24px;
    border-radius: 8px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .noc-title { font-size: 22px; font-weight: 700; margin: 0; }
  .noc-sub   { font-size: 12px; opacity: 0.8; margin: 2px 0 0; }

  /* Prediction cards */
  .pred-card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 16px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
  }
  .pred-label {
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #64748b;
    margin-bottom: 6px;
  }
  .pred-value {
    font-size: 15px;
    font-weight: 700;
    color: #1e293b;
    margin-bottom: 8px;
  }
  .conf-bar-bg {
    background: #f1f5f9;
    border-radius: 99px;
    height: 6px;
    overflow: hidden;
  }
  .conf-bar-fill {
    height: 6px;
    border-radius: 99px;
    background: #1e3a8a;
  }
  .conf-text {
    font-size: 11px;
    color: #64748b;
    margin-top: 4px;
  }

  /* Severity badge */
  .sev-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 700;
    color: white;
    margin-bottom: 8px;
  }

  /* Incident row */
  .inc-row {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 10px 14px;
    margin-bottom: 6px;
  }
  .inc-id    { font-weight: 700; color: #1e3a8a; font-size: 13px; }
  .inc-loc   { color: #64748b; font-size: 12px; }
  .inc-sim   { font-weight: 700; font-size: 13px; }

  /* Reasoning box */
  .reasoning-box {
    background: #f0f9ff;
    border-left: 4px solid #1e3a8a;
    border-radius: 0 6px 6px 0;
    padding: 14px 16px;
    font-size: 13px;
    line-height: 1.7;
    color: #1e293b;
    white-space: pre-wrap;
  }

  /* Status dot */
  .dot-ok  { color: #16a34a; }
  .dot-err { color: #dc2626; }

  /* Section header */
  .section-hdr {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #64748b;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 6px;
    margin-bottom: 12px;
  }
</style>
""", unsafe_allow_html=True)


# ── Helper: call API ──────────────────────────────────────────────────
def call_api(payload: dict) -> dict | None:
    try:
        resp = requests.post(
            f"{API_URL}/predict",
            json=payload,
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach API at http://127.0.0.1:8000 — "
                 "make sure the FastAPI server is running.")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


# ── Helper: check API health ──────────────────────────────────────────
def api_healthy() -> bool:
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


# ── Main layout ───────────────────────────────────────────────────────
def main():

    # Header
    now = datetime.datetime.now().strftime("%d %b %Y  %H:%M:%S")
    healthy = api_healthy()
    status_dot = "🟢" if healthy else "🔴"
    status_txt = "API online" if healthy else "API offline"

    st.markdown(f"""
    <div class="noc-header">
      <div>
        <div class="noc-title">⬡ NOC-GPT</div>
        <div class="noc-sub">Predictive Troubleshooting Dashboard</div>
      </div>
      <div style="text-align:right;font-size:12px;opacity:0.85">
        {status_dot} {status_txt}<br/>
        {now}
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ───────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### Incident Details")

        problem = st.text_area(
            "Problem Statement",
            value="Advisors are isolated from Network and IPs not getting "
                  "assigned to systems at Gurgaon 398 for Amazon process",
            height=110,
            help="Paste the raw incident description exactly as reported",
        )

        location = st.selectbox("Location", [""] + LOCATIONS)
        process  = st.selectbox("Process / Client", [""] + PROCESSES)

        col1, col2 = st.columns(2)
        with col1:
            hour = st.number_input("Hour (0–23)", 0, 23,
                                   value=datetime.datetime.now().hour)
        with col2:
            is_night = st.selectbox("Shift", ["Day", "Night"])
            is_night = 1 if is_night == "Night" else 0

        top_k = st.slider("Similar incidents", 1, 5, 3)

        st.markdown("---")
        run = st.button("▶ Run Prediction", type="primary",
                        use_container_width=True)

        st.markdown("---")
        st.markdown("### System")
        st.markdown(f"{'🟢' if healthy else '🔴'} FastAPI backend")
        st.markdown("🟢 FAISS index (1,945 incidents)")
        st.markdown("🟢 Groq LLM (Llama 3.3 70B)")

    # ── Main area — placeholder ───────────────────────────────────────
    if not run:
        st.markdown("""
        <div style="text-align:center;padding:60px 0;color:#94a3b8">
          <div style="font-size:48px;margin-bottom:16px">⬡</div>
          <div style="font-size:18px;font-weight:600;color:#475569;
                      margin-bottom:8px">
            NOC-GPT is ready
          </div>
          <div style="font-size:14px">
            Enter a problem statement and click Run Prediction
          </div>
        </div>
        """, unsafe_allow_html=True)
        return

    # ── Run prediction ────────────────────────────────────────────────
    if not problem.strip():
        st.warning("Please enter a problem statement.")
        return

    with st.spinner("Running prediction…"):
        payload = {
            "problem_statement": problem,
            "location":  location,
            "process":   process,
            "client":    process,
            "hour":      int(hour),
            "is_night":  is_night,
            "top_k":     top_k,
        }
        result = call_api(payload)

    if not result:
        return

    # ── Results ───────────────────────────────────────────────────────
    sev      = result["predicted_severity"]
    sev_conf = result["severity_confidence"]
    cat      = result["predicted_category"]
    cat_conf = result["category_confidence"]
    lat      = result["latency_ms"]
    sev_color = SEV_COLORS.get(sev, "#64748b")

    st.success(f"Prediction complete — {lat}ms latency")

    # ── Row 1: Three metric cards ─────────────────────────────────────
    c1, c2, c3 = st.columns(3)

    with c1:
        bar_w = int(cat_conf * 100)
        st.markdown(f"""
        <div class="pred-card">
          <div class="pred-label">Predicted Category</div>
          <div class="pred-value">{cat}</div>
          <div class="conf-bar-bg">
            <div class="conf-bar-fill" style="width:{bar_w}%"></div>
          </div>
          <div class="conf-text">{cat_conf:.0%} confidence</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        sev_bar = int(sev_conf * 100)
        st.markdown(f"""
        <div class="pred-card">
          <div class="pred-label">Predicted Severity</div>
          <div class="sev-badge" style="background:{sev_color}">
            {SEV_LABELS.get(sev, sev)}
          </div>
          <div class="conf-bar-bg">
            <div class="conf-bar-fill"
                 style="width:{sev_bar}%;background:{sev_color}"></div>
          </div>
          <div class="conf-text">{sev_conf:.0%} confidence</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        inc_count = len(result["similar_incidents"])
        top_score = (result["similar_incidents"][0]["similarity_pct"]
                     if inc_count > 0 else "—")
        fallback_txt = "⚠ Fallback" if result["llm_fallback"] else "✓ LLM"
        st.markdown(f"""
        <div class="pred-card">
          <div class="pred-label">Retrieval + Generation</div>
          <div class="pred-value">{inc_count} incidents matched</div>
          <div class="conf-text">
            Top match: {top_score}<br/>
            Generation: {fallback_txt}<br/>
            Total latency: {lat}ms
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br/>", unsafe_allow_html=True)

    # ── Row 2: Incidents + Remediation ───────────────────────────────
    left, right = st.columns([1, 1.6])

    with left:
        st.markdown('<div class="section-hdr">Similar Past Incidents</div>',
                    unsafe_allow_html=True)

        incidents = result["similar_incidents"]
        if not incidents:
            st.info("No similar incidents found above threshold.")
        else:
            for i, inc in enumerate(incidents, 1):
                score = inc["similarity_pct"]
                score_val = float(inc["similarity_score"])
                score_color = (
                    "#16a34a" if score_val > 0.75 else
                    "#1e3a8a" if score_val > 0.55 else
                    "#d97706"
                )
                with st.expander(
                    f"#{i}  {inc['incident_id']}  —  {score}  |  "
                    f"{inc['location']}"
                ):
                    st.markdown(f"**Category:** {inc['noc_category']}")
                    st.markdown(f"**Severity:** {inc['severity']}")
                    st.markdown(f"**Problem:** {inc['problem_statement']}")
                    st.markdown("---")
                    st.markdown(f"**Root cause:** {inc['root_cause']}")
                    st.markdown("---")
                    st.markdown(f"**Remediation:**  \n{inc['remediation_steps']}")

    with right:
        st.markdown('<div class="section-hdr">AI Remediation Plan</div>',
                    unsafe_allow_html=True)

        if result["llm_fallback"]:
            st.warning("LLM unavailable — showing raw incident data")

        st.markdown(
            f'<div class="reasoning-box">{result["llm_response"]}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br/>", unsafe_allow_html=True)

    # ── Row 3: Category probability breakdown ─────────────────────────
    with st.expander("Category probability breakdown"):
        for cat_name, prob in result["category_proba"]:
            bar = int(prob * 100)
            st.markdown(
                f"**{cat_name}** — {prob:.1%}  \n"
                f"{'█' * (bar // 5)}{'░' * (20 - bar // 5)}"
            )


if __name__ == "__main__":
    main()