"""
llm.py
------
LLM integration using Groq API (Llama 3.3 70B Versatile).

Responsibilities:
  1. Build a structured prompt from ML predictions + retrieved incidents
  2. Call Groq API with streaming support
  3. Return the generated remediation plan
  4. Handle API failures gracefully — system must work without LLM

Why Groq + Llama 3.3 70B Versatile:
  - Free tier with generous rate limits
  - Sub-second response latency (fastest available)
  - Native streaming — engineer sees output appearing immediately
  - Model name configurable via .env — no code change needed if deprecated

Run standalone test:
    python src/llm.py
"""

import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()


# ── Prompt template ───────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a senior NOC engineer at Teleperformance India \
with 10 years of experience resolving network incidents.

You reason ONLY from the historical incidents provided as context.
You NEVER fabricate ISP contact details, command syntax, or incident \
data not present in the context.
You ALWAYS cite which incident ID informed each recommendation.
You flag assumptions explicitly.
You MUST keep answers extremely short and operational.
No long paragraphs.

Your output must follow this exact structure:
1. ROOT CAUSE ASSESSMENT (1-2 sentences)
2. KEY INSIGHT (the most important non-obvious observation)
3. STEP-BY-STEP REMEDIATION (numbered, max 5 steps, bullet points)
4. WHAT NOT TO DO (max 2 bullet points, 1-2 things to avoid based on the evidence)
5. ESCALATION PATH (who to call and in what order,one line)"""


def build_prompt(
    problem_statement: str,
    predicted_category: str,
    category_confidence: float,
    predicted_severity: str,
    severity_confidence: float,
    similar_incidents: list[dict],
    location: str = "",
    process: str = "",
) -> str:
    """
    Assemble the full prompt sent to the LLM.

    Structure:
      - ML predictions give the model structured context up front
      - Retrieved incidents give it real historical grounding
      - Current incident is stated last so the model focuses on it
      - Explicit output format prevents rambling
    """
    # Format similar incidents as numbered context blocks
    incidents_block = ""
    for i, inc in enumerate(similar_incidents, 1):
        incidents_block += f"""
INCIDENT {i} (Similarity: {inc.get('similarity_pct', 'N/A')}):
  ID:            {inc['incident_id']}
  Location:      {inc['location']}
  Problem:       {inc['problem_statement']}
  Root Cause:    {inc['root_cause']}
  Symptoms:      {inc.get('technical_symptoms', 'N/A')}
  Resolution:    {inc.get('remediation_steps', 'N/A')[:300]}
"""

    if not incidents_block:
        incidents_block = "\n  No similar incidents found — reason from first principles.\n"

    loc_proc = ""
    if location:
        loc_proc += f"\n  Location: {location}"
    if process:
        loc_proc += f"\n  Process:  {process}"

    prompt = f"""
=== ML PREDICTION CONTEXT ===
  Predicted Category : {predicted_category} ({category_confidence:.0%} confidence)
  Predicted Severity : {predicted_severity} ({severity_confidence:.0%} confidence)

=== SIMILAR HISTORICAL INCIDENTS ===
{incidents_block}
=== CURRENT INCIDENT ==={loc_proc}
  Problem Statement: {problem_statement}

=== YOUR TASK ===
Analyse the current incident using the historical incidents as evidence.
Identify the most likely root cause and provide a specific, actionable
remediation plan. Be direct — this is a live P1 situation.
"""
    return prompt


def call_groq(
    prompt: str,
    stream: bool = False,
    temperature: float = 0.2,
    max_tokens: int = 800,
) -> str:
    """
    Call Groq API and return the response text.

    Model is read from .env GROQ_MODEL variable.
    Falls back to llama-3.3-70b-versatile if not set.

    temperature=0.2 keeps responses factual and consistent.
    A NOC remediation plan is not creative writing.
    """
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    model  = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": prompt},
    ]

    if stream:
        response_text = ""
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in completion:
            delta = chunk.choices[0].delta.content or ""
            print(delta, end="", flush=True)
            response_text += delta
        print()
        return response_text
    else:
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )
        return completion.choices[0].message.content


def generate_remediation(
    problem_statement: str,
    predicted_category: str,
    category_confidence: float,
    predicted_severity: str,
    severity_confidence: float,
    similar_incidents: list[dict],
    location: str = "",
    process: str = "",
    stream: bool = False,
) -> dict:
    """
    Main entry point called by pipeline.py.

    Returns a dict with:
      response  — the LLM-generated remediation plan
      prompt    — the full prompt sent (for debugging)
      error     — None if successful, error message if failed
      fallback  — True if LLM failed and we returned raw incidents
    """
    prompt = build_prompt(
        problem_statement=problem_statement,
        predicted_category=predicted_category,
        category_confidence=category_confidence,
        predicted_severity=predicted_severity,
        severity_confidence=severity_confidence,
        similar_incidents=similar_incidents,
        location=location,
        process=process,
    )

    try:
        response = call_groq(prompt, stream=stream)
        return {
            "response": response,
            "prompt":   prompt,
            "error":    None,
            "fallback": False,
        }

    except Exception as e:
        print(f"\n  LLM unavailable: {e}")
        print("  Falling back to raw retrieved incidents.\n")
        fallback_text = _build_fallback_response(
            similar_incidents, predicted_category, predicted_severity
        )
        return {
            "response": fallback_text,
            "prompt":   prompt,
            "error":    str(e),
            "fallback": True,
        }


def _build_fallback_response(
    similar_incidents: list[dict],
    category: str,
    severity: str,
) -> str:
    """
    If the LLM API is unavailable, return a structured summary
    of the raw retrieved incidents so the engineer still has
    actionable information.

    This is the graceful degradation path — the system must
    never be the reason an incident takes longer to resolve.
    """
    lines = [
        "[FALLBACK MODE — LLM unavailable]",
        f"Predicted: {category} | {severity}",
        "",
        "Based on similar past incidents:",
        "",
    ]
    for i, inc in enumerate(similar_incidents, 1):
        lines += [
            f"  {i}. {inc['incident_id']} ({inc.get('similarity_pct', 'N/A')})",
            f"     Root cause: {inc['root_cause']}",
            f"     Resolution: {inc.get('remediation_steps', 'N/A')[:200]}",
            "",
        ]
    return "\n".join(lines)


if __name__ == "__main__":
    print("=" * 55)
    print("NOC-GPT  |  LLM Integration Test")
    print("=" * 55)

    # Sample retrieved incidents (mimicking retriever output)
    sample_incidents = [
        {
            "incident_id":        "INC0847",
            "location":           "Gurgaon 398 (Delhi NCR)",
            "problem_statement":  "Advisors isolated from network at Gurgaon 398 for Amazon",
            "root_cause":         "Fiber cut due to civic construction near Gurgaon 398 ISP manhole. DHCP appeared broken because upstream WAN was down.",
            "technical_symptoms": "BGP neighbor down, link-protocol down on WAN uplink",
            "remediation_steps":  "Manual failover to Airtel secondary. Coordinated with TATA NOC for fiber restoration. Monitored 48h.",
            "similarity_pct":     "97.0%",
        },
        {
            "incident_id":        "INC1203",
            "location":           "Gurgaon 94-95 (Delhi NCR)",
            "problem_statement":  "Network connectivity lost for Amazon advisors at Gurgaon 94-95",
            "root_cause":         "BGP route flapping due to TATA ISP backbone instability.",
            "technical_symptoms": "BGP route withdrawals, high packet loss on MPLS circuit",
            "remediation_steps":  "BGP route dampening implemented. Engaged TATA L3. Secondary ISP activated.",
            "similarity_pct":     "84.0%",
        },
        {
            "incident_id":        "INC0391",
            "location":           "Mohali 40A (Punjab)",
            "problem_statement":  "Network isolation at Mohali 40A, IPs not assigned to systems",
            "root_cause":         "MUX port failure at ISP POP. DHCP appeared broken because server unreachable across failed link.",
            "technical_symptoms": "Interface down on WAN uplink, no DHCP leases renewed",
            "remediation_steps":  "ISP dispatched field engineer. 4G backup activated. MUX port replaced.",
            "similarity_pct":     "79.0%",
        },
    ]

    print("\nCalling Groq API with streaming...\n")
    print("-" * 55)

    result = generate_remediation(
        problem_statement=(
            "Advisors are isolated from Network and IPs not getting "
            "assigned to systems at Gurgaon 398 for Amazon process"
        ),
        predicted_category="WAN/Circuit & ISP Failure",
        category_confidence=0.91,
        predicted_severity="P1",
        severity_confidence=0.89,
        similar_incidents=sample_incidents,
        location="Gurgaon 398 (Delhi NCR)",
        process="Amazon",
        stream=True,
    )

    print("-" * 55)

    if result["error"]:
        print(f"\nError: {result['error']}")
        print("(Fallback response shown above)")
    else:
        print("\n✓ LLM response received successfully")
        print(f"  Model : {os.environ.get('GROQ_MODEL', 'llama-3.3-70b-versatile')}")
        print(f"  Tokens: ~{len(result['response'].split())} words generated")

    print("\n=== LLM test complete ===")
    print("Next: python src/pipeline.py")
