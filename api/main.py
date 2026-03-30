"""
api/main.py
-----------
FastAPI REST API for NOC-GPT predictions.

Endpoints:
  GET  /health    — liveness check
  GET  /categories — list known NOC categories
  POST /predict   — full inference pipeline

Run:
    uvicorn api.main:app --reload --port 8000

Docs:
    http://127.0.0.1:8000/docs
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from datetime import datetime
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pipeline import NOCPipeline, get_pipeline


# ── App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="NOC-GPT Predictive Troubleshooting API",
    description="AI-powered incident triage and remediation for NOC operations",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    problem_statement: str = Field(
        ...,
        min_length=10,
        example="Advisors are isolated from Network and IPs not getting assigned at Gurgaon 398 for Amazon process",
    )
    location: str = Field(default="", example="Gurgaon 398 (Delhi NCR)")
    process:  str = Field(default="", example="Amazon")
    client:   str = Field(default="", example="Amazon")
    hour:     int = Field(default=12, ge=0, le=23)
    is_night: int = Field(default=0,  ge=0, le=1)
    top_k:    int = Field(default=3,  ge=1, le=5)


class SimilarIncident(BaseModel):
    incident_id:        str
    location:           str
    problem_statement:  str
    root_cause:         str
    remediation_steps:  str
    noc_category:       str
    severity:           str
    similarity_score:   float
    similarity_pct:     str


class PredictResponse(BaseModel):
    problem_statement:   str
    predicted_category:  str
    category_confidence: float
    category_proba:      list
    predicted_severity:  str
    severity_confidence: float
    similar_incidents:   list[SimilarIncident]
    llm_response:        str
    llm_fallback:        bool
    latency_ms:          int
    model_version:       str
    timestamp:           str


# ── Startup ───────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    get_pipeline()
    print("NOC-GPT API ready.")


# ── Routes ────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status":    "ok",
        "timestamp": datetime.utcnow().isoformat(),
        "version":   "1.0.0",
    }


@app.get("/categories")
def get_categories(pipeline: NOCPipeline = Depends(get_pipeline)):
    return {
        "categories": sorted(pipeline.cat_pipeline.classes_.tolist()),
        "count":      len(pipeline.cat_pipeline.classes_),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(
    request: PredictRequest,
    pipeline: NOCPipeline = Depends(get_pipeline),
):
    try:
        result = pipeline.run(
            problem_statement=request.problem_statement,
            location=request.location,
            process=request.process,
            client=request.client,
            hour=request.hour,
            is_night=request.is_night,
            top_k=request.top_k,
            stream_llm=False,
        )

        return PredictResponse(
            problem_statement   = result["problem_statement"],
            predicted_category  = result["predicted_category"],
            category_confidence = result["category_confidence"],
            category_proba      = result["category_proba"],
            predicted_severity  = result["predicted_severity"],
            severity_confidence = result["severity_confidence"],
            similar_incidents   = result["similar_incidents"],
            llm_response        = result["llm_response"],
            llm_fallback        = result["llm_fallback"],
            latency_ms          = result["latency_ms"],
            model_version       = result["model_version"],
            timestamp           = datetime.utcnow().isoformat(),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))