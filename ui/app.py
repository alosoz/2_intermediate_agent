import streamlit as st
import requests

API_URL = "http://api:8000"

st.set_page_config(
    page_title="Multi-Specialist Agent",
    page_icon="🏥",
    layout="wide",
)

# ─────────────────────────────────────────────
# SIDEBAR — top_k slider
# ─────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    top_k = st.slider(
        "Number of specialists to consult",
        min_value=1,
        max_value=20,
        value=5,
        step=1,
        help="The Supervisor LLM will select the most relevant specialists for the case.",
    )
    st.caption(f"**{top_k}** specialist(s) will analyze this case in parallel.")
    st.divider()
    st.markdown("**How it works:**")
    st.markdown("1. Supervisor selects specialists")
    st.markdown("2. All run **in parallel**")
    st.markdown("3. Aggregator synthesizes results")

# ─────────────────────────────────────────────
# MAIN AREA
# ─────────────────────────────────────────────
st.title("🏥 Multi-Specialist Medical Agent")
st.caption("Supervisor → Parallel Fan-Out → Aggregator · Powered by LangGraph")

case_input = st.text_area(
    "Medical Case Description",
    height=220,
    placeholder=(
        "e.g. 68-year-old female with 2-week history of progressive shortness of breath, "
        "bilateral leg swelling, orthopnea. BNP 1,450 pg/mL. ECG: sinus tachycardia, LBBB..."
    ),
)

if st.button("🔍 Analyze with Specialists", type="primary"):
    if not case_input.strip():
        st.warning("Please enter a medical case description.")
    else:
        with st.spinner(f"Running {top_k} specialist(s) in parallel..."):
            try:
                resp = requests.post(
                    f"{API_URL}/analyze",
                    json={"text": case_input, "top_k": top_k},
                    timeout=180,
                )
                resp.raise_for_status()
                data = resp.json()

                # ── Integrated Summary ──────────────────────
                st.success("✅ Integrated Clinical Summary")
                st.write(data["final_summary"])

                st.divider()

                # ── Specialists selected ────────────────────
                selected = data.get("specialists_selected", [])
                st.caption(
                    f"**{len(selected)} specialist(s) consulted:** "
                    + ", ".join(s.replace("_", " ").title() for s in selected)
                )

                # ── Individual assessments in tabs ──────────
                assessments = data.get("assessments", [])
                if assessments:
                    st.subheader("📋 Individual Specialist Assessments")
                    tabs = st.tabs([a["role"] for a in assessments])
                    for tab, assessment in zip(tabs, assessments):
                        with tab:
                            st.markdown(assessment["assessment"])

            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to API. Are the Docker containers running?")
            except requests.exceptions.Timeout:
                st.error("Request timed out. Try reducing the number of specialists.")
            except Exception as e:
                st.error(f"Error: {e}")
