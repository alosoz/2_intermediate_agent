from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from agent import graph, SPECIALISTS

app = FastAPI(
    title="Intermediate Agent API",
    description="Supervisor → Parallel Specialist Fan-Out → Aggregator",
    version="1.0.0",
)


# ─────────────────────────────────────────────
# REQUEST / RESPONSE MODELS
# ─────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    text: str
    top_k: int = Field(default=5, ge=1, le=20)  # 1–20 specialists


class SpecialistResult(BaseModel):
    role: str
    key: str
    assessment: str


class AnalyzeResponse(BaseModel):
    specialists_selected: list[str]    # Which specialists were chosen
    assessments: list[SpecialistResult]
    final_summary: str


# ─────────────────────────────────────────────
# HEALTH CHECK
# ─────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok"}


# ─────────────────────────────────────────────
# SPECIALISTS LIST
# Useful for the UI to display available options
# ─────────────────────────────────────────────
@app.get("/specialists")
def list_specialists():
    return {
        key: {"name": info["name"], "description": info["description"]}
        for key, info in SPECIALISTS.items()
    }


# ─────────────────────────────────────────────
# MAIN ANALYZE ENDPOINT
# ─────────────────────────────────────────────
@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Case description cannot be empty.")

    initial_state = {
        "case_description": req.text,
        "top_k": req.top_k,
        "specialists_to_run": [],
        "assessments": [],
        "final_summary": "",
    }

    try:
        result = graph.invoke(initial_state)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Graph execution error: {str(e)}")

    return AnalyzeResponse(
        specialists_selected=result.get("specialists_to_run", []),
        assessments=result.get("assessments", []),
        final_summary=result.get("final_summary", ""),
    )
