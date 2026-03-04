import os
import re
import json
import operator
from typing import TypedDict, Annotated, List

from dotenv import load_dotenv
import litellm
from langgraph.graph import StateGraph, END
from langgraph.types import Send

load_dotenv()
MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")


# ─────────────────────────────────────────────
# 1. SPECIALIST REGISTRY
# 20 specialists — each has a key, name, description.
# The supervisor picks top_k keys from this list.
# ─────────────────────────────────────────────
SPECIALISTS = {
    "general_practitioner": {
        "name": "General Practitioner",
        "description": "Broad clinical overview, triage, and coordination of care.",
    },
    "cardiologist": {
        "name": "Cardiologist",
        "description": "Heart and vascular diseases, ECG interpretation, cardiac medications.",
    },
    "neurologist": {
        "name": "Neurologist",
        "description": "Brain, spinal cord, and peripheral nervous system disorders.",
    },
    "nephrologist": {
        "name": "Nephrologist",
        "description": "Kidney disease, electrolyte imbalances, renal replacement therapy.",
    },
    "pulmonologist": {
        "name": "Pulmonologist",
        "description": "Lung and respiratory conditions, ventilation, oxygen therapy.",
    },
    "hematologist": {
        "name": "Hematologist",
        "description": "Blood disorders, coagulation, anemia, and malignancies of the blood.",
    },
    "endocrinologist": {
        "name": "Endocrinologist",
        "description": "Hormonal and metabolic disorders including diabetes and thyroid disease.",
    },
    "oncologist": {
        "name": "Oncologist",
        "description": "Cancer diagnosis, staging, chemotherapy, and palliative oncology.",
    },
    "geriatrician": {
        "name": "Geriatrician",
        "description": "Complex care for elderly patients, polypharmacy, and frailty.",
    },
    "psychiatrist": {
        "name": "Psychiatrist",
        "description": "Mental health disorders, psychotropic medications, and liaison psychiatry.",
    },
    "infectious_disease": {
        "name": "Infectious Disease Specialist",
        "description": "Bacterial, viral, fungal infections, antimicrobial stewardship.",
    },
    "rheumatologist": {
        "name": "Rheumatologist",
        "description": "Autoimmune and inflammatory conditions, arthritis, connective tissue disease.",
    },
    "vascular_surgeon": {
        "name": "Vascular Surgeon",
        "description": "Arterial and venous disease, limb ischaemia, aneurysms.",
    },
    "cardiothoracic_surgeon": {
        "name": "Cardiothoracic Surgeon",
        "description": "Surgical management of heart and chest conditions.",
    },
    "radiologist": {
        "name": "Radiologist",
        "description": "Interpretation of imaging studies: X-ray, CT, MRI, ultrasound.",
    },
    "clinical_pharmacist": {
        "name": "Clinical Pharmacist",
        "description": "Medication review, drug interactions, dosing in organ impairment.",
    },
    "dietitian": {
        "name": "Clinical Dietitian",
        "description": "Nutritional assessment, therapeutic diets, and supplementation.",
    },
    "physiotherapist": {
        "name": "Physiotherapist",
        "description": "Rehabilitation, mobility, respiratory physiotherapy.",
    },
    "palliative_care": {
        "name": "Palliative Care Specialist",
        "description": "Symptom management, end-of-life planning, and patient goals of care.",
    },
    "emergency_physician": {
        "name": "Emergency Physician",
        "description": "Acute stabilisation, red flag identification, and urgent workup.",
    },
}

# Pre-build a numbered menu string for the supervisor prompt
SPECIALIST_MENU = "\n".join(
    f"- {key}: {info['name']} — {info['description']}"
    for key, info in SPECIALISTS.items()
)


# ─────────────────────────────────────────────
# 2. AGENT STATE
# operator.add on assessments = each parallel
# specialist APPENDS its result (never overwrites).
# ─────────────────────────────────────────────
class AgentState(TypedDict):
    case_description: str                                   # The medical case text
    top_k: int                                              # How many specialists to consult
    specialists_to_run: List[str]                           # Keys chosen by supervisor
    assessments: Annotated[List[dict], operator.add]        # Collected in parallel
    final_summary: str                                      # Aggregator output


# ─────────────────────────────────────────────
# 3. SUPERVISOR NODE
# Reads the case and picks exactly top_k
# specialist keys from the registry.
# Falls back to padding if LLM returns fewer.
# ─────────────────────────────────────────────
def supervisor_node(state: AgentState) -> dict:
    top_k = state.get("top_k", 5)

    prompt = f"""You are a clinical case supervisor.
Read the medical case below and select exactly {top_k} specialists from the list
who are MOST relevant to this specific case.

AVAILABLE SPECIALISTS:
{SPECIALIST_MENU}

MEDICAL CASE:
{state['case_description']}

Return ONLY a valid JSON array of exactly {top_k} specialist keys.
Example: ["cardiologist", "nephrologist", "pulmonologist"]
No explanation — just the JSON array."""

    response = litellm.completion(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    raw = response.choices[0].message.content.strip()

    # Robust parsing — extract the first [...] found in the response
    match = re.search(r"\[.*?\]", raw, re.DOTALL)
    try:
        keys = json.loads(match.group()) if match else []
        # Keep only valid keys
        keys = [k for k in keys if k in SPECIALISTS]
    except Exception:
        keys = []

    # Pad with defaults if LLM returned fewer than top_k valid keys
    if len(keys) < top_k:
        defaults = [k for k in SPECIALISTS if k not in keys]
        keys += defaults[: top_k - len(keys)]

    return {"specialists_to_run": keys[:top_k]}


# ─────────────────────────────────────────────
# 4. FAN-OUT ROUTING
# Returns a list of Send objects — one per
# selected specialist. LangGraph runs them all
# in parallel and merges via operator.add.
# ─────────────────────────────────────────────
def route_to_specialists(state: AgentState) -> list:
    return [
        Send(
            "specialist_runner",
            {
                "case_description": state["case_description"],
                "specialist_key": key,
            },
        )
        for key in state["specialists_to_run"]
    ]


# ─────────────────────────────────────────────
# 5. SPECIALIST RUNNER NODE
# Each instance receives one specialist key.
# Runs independently and in parallel.
# ─────────────────────────────────────────────
def specialist_runner(state: dict) -> dict:
    key = state["specialist_key"]
    specialist = SPECIALISTS[key]

    prompt = f"""You are a {specialist['name']}.
Your area of expertise: {specialist['description']}

Analyze the medical case below from your specialist perspective.
Structure your response with these sections:
1. Key Findings (relevant to your specialty)
2. Differential Diagnosis
3. Recommended Investigations
4. Treatment / Management Plan

MEDICAL CASE:
{state['case_description']}

Be specific, concise, and clinically precise. Respond in English."""

    response = litellm.completion(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    assessment_text = response.choices[0].message.content.strip()

    # operator.add will append this dict to the assessments list
    return {
        "assessments": [
            {
                "role": specialist["name"],
                "key": key,
                "assessment": assessment_text,
            }
        ]
    }


# ─────────────────────────────────────────────
# 6. AGGREGATOR NODE
# Receives ALL specialist results merged into
# state["assessments"] and synthesizes them
# into one unified clinical summary.
# ─────────────────────────────────────────────
def aggregator_node(state: AgentState) -> dict:
    # Build combined text from all assessments
    combined = "\n\n".join(
        f"=== {a['role']} ===\n{a['assessment']}"
        for a in state["assessments"]
    )

    prompt = f"""You are a senior clinical consultant synthesizing input from multiple specialists.

Below are assessments from {len(state['assessments'])} specialists who reviewed the same case.
Synthesize these into ONE integrated clinical summary covering:

1. Most-likely diagnosis and rationale
2. Critical red flags requiring urgent action
3. Key areas of consensus across specialists
4. Key areas of divergence (if any)
5. Prioritized management plan

SPECIALIST ASSESSMENTS:
{combined}

Write a clear, structured, senior-level clinical summary in English.
Do not simply list — synthesize and prioritize."""

    response = litellm.completion(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    summary = response.choices[0].message.content.strip()

    return {"final_summary": summary}


# ─────────────────────────────────────────────
# 7. GRAPH CONSTRUCTION
# supervisor → fan-out → parallel specialists
# → aggregator → END
# ─────────────────────────────────────────────
workflow = StateGraph(AgentState)

workflow.add_node("supervisor", supervisor_node)
workflow.add_node("specialist_runner", specialist_runner)
workflow.add_node("aggregator", aggregator_node)

workflow.set_entry_point("supervisor")

# supervisor → route_to_specialists → fan-out to specialist_runner (parallel)
workflow.add_conditional_edges(
    "supervisor",
    route_to_specialists,
    ["specialist_runner"],
)

# Each specialist_runner → aggregator
workflow.add_edge("specialist_runner", "aggregator")
workflow.add_edge("aggregator", END)

graph = workflow.compile()
