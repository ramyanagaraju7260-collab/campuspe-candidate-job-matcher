"""
app.py
======
Interactive Streamlit Application for Candidate-Job Suitability Evaluation.
100% Local Execution | Zero Paid APIs.
Supports:
  - PDF resume upload (via pypdf) or plain text paste
  - Job Description text input
  - 3 one-click sample test presets
  - Visual metrics, suitability badges, skills breakdown, experience/qualification cards, and JSON output
"""

import io, json, os, sys
import streamlit as st
from pypdf import PdfReader
from predict import predict

st.set_page_config(
    page_title="CampusPe | Candidate-Job Suitability Matcher",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Sample Presets ────────────────────────────────────────────────────────────
PRESETS = {
    "Select a preset...": {
        "resume": "",
        "jd": ""
    },
    "Strong Match": {
        "resume": (
            "Senior Machine Learning Engineer with 5 years of industry experience. "
            "Expert in Python, Machine Learning, Deep Learning, PyTorch, TensorFlow, Docker, and Scikit-learn. "
            "Spearheaded production recommendation pipelines. "
            "Education: Master's Degree in Computer Science."
        ),
        "jd": (
            "We are hiring a Machine Learning Engineer with 4+ years of hands-on experience. "
            "Mandatory skills: Python, Machine Learning, Deep Learning, PyTorch, Docker. "
            "Minimum qualification: Bachelor's degree or higher."
        )
    },
    "Partial / Missing Experience Info": {
        "resume": (
            "Enthusiastic Data Analyst proficient in SQL, Excel, Python, and Data Visualization. "
            "Built end-to-end interactive reporting dashboards and performed cohort analysis. "
            "Education: Bachelor's in Mathematics."
        ),
        "jd": (
            "Seeking a Data Analyst with 3+ years of experience. "
            "Required skills: SQL, Excel, Python, Data Visualization, Tableau. "
            "Education: Bachelor's or Master's degree."
        )
    },
    "Keyword-Stuffed Senior Mismatch": {
        "resume": (
            "Dynamic enthusiastic tech enthusiast. "
            "Skills: Python, Machine Learning, Deep Learning, Docker, Kubernetes, AWS, SQL, "
            "TensorFlow, PyTorch, NLP, Computer Vision, CI/CD, Microservices, TypeScript, LLMs. "
            "Recent bootcamp graduate eager to join as Director of Infrastructure with 0 years formal experience. "
            "Education: None."
        ),
        "jd": (
            "Principal DevOps Cloud Architect. Requires 8+ years of production experience managing Kubernetes, AWS, "
            "Terraform, CI/CD, Linux. Minimum education: Bachelor's in Engineering."
        )
    }
}


def extract_text_from_pdf(pdf_file) -> str:
    """Extract and concatenate text from uploaded PDF file."""
    try:
        reader = PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
        return text.strip()
    except Exception as e:
        st.error(f"Error parsing PDF: {e}")
        return ""


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align: center; margin-bottom: 25px;">
    <h1 style="color: #1E3A8A; margin-bottom: 5px;">🎯 Candidate-Job Suitability Matcher</h1>
    <p style="font-size: 1.15rem; color: #4B5563;">
        AI/ML Resume Screening System &middot; <strong>100% Local Execution &middot; Zero Paid APIs</strong>
    </p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar Presets ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚡ Sample Test Presets")
    st.markdown("Load pre-configured test scenarios to test model behavior on normal matches, missing information, and keyword stuffing:")
    
    preset_choice = st.selectbox(
        "Choose a Test Scenario:",
        list(PRESETS.keys()),
        index=0
    )

    if preset_choice != "Select a preset...":
        st.session_state["resume_input"] = PRESETS[preset_choice]["resume"]
        st.session_state["jd_input"] = PRESETS[preset_choice]["jd"]

    st.markdown("---")
    st.markdown("### 📊 System Metadata")
    st.markdown("- **Model**: Logistic Regression (Macro-F1: 0.992)")
    st.markdown("- **Embeddings**: `all-MiniLM-L6-v2` (Local)")
    st.markdown("- **Feature Dimensions**: 18 structured + semantic")
    st.markdown("- **Inference Latency**: ~0.2 ms")

# ── Input Columns ─────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="medium")

with col_left:
    st.subheader("📄 Candidate Resume")
    input_mode = st.radio("Input Method:", ["Plain Text Paste", "PDF File Upload"], horizontal=True)

    if input_mode == "PDF File Upload":
        uploaded_pdf = st.file_uploader("Upload candidate resume (PDF):", type=["pdf"])
        if uploaded_pdf is not None:
            extracted_pdf_text = extract_text_from_pdf(uploaded_pdf)
            resume_text = st.text_area(
                "Extracted Resume Content:",
                value=extracted_pdf_text,
                height=260,
                key="resume_pdf_area"
            )
        else:
            resume_text = st.text_area(
                "Or paste resume text below:",
                value=st.session_state.get("resume_input", ""),
                height=260,
                key="resume_text_area_empty"
            )
    else:
        resume_text = st.text_area(
            "Paste Resume Text:",
            value=st.session_state.get("resume_input", ""),
            height=280,
            placeholder="Paste raw resume text including skills, experience years, and education...",
            key="resume_text_area"
        )

with col_right:
    st.subheader("📋 Job Description")
    st.write("Target role requirements, mandatory skills, and qualifications:")
    jd_text = st.text_area(
        "Job Description Text:",
        value=st.session_state.get("jd_input", ""),
        height=280,
        placeholder="e.g. Looking for a Backend Developer with 3+ years experience. Required skills: Python, SQL, REST APIs. Bachelor's required...",
        key="jd_text_area"
    )

eval_button = st.button("🚀 Evaluate Candidate Suitability", type="primary", use_container_width=True)

# ── Results Section ───────────────────────────────────────────────────────────
if eval_button:
    if not resume_text.strip() or not jd_text.strip():
        st.warning("⚠️ Please provide both a Resume and a Job Description before evaluating.")
    else:
        with st.spinner("Analyzing candidate suitability (local semantic & structured models)..."):
            result = predict(resume_text, jd_text)

        st.markdown("---")
        st.subheader("📈 Evaluation Results")

        score = result["matching_score"]
        suitability = result["suitability"]

        # Color-coded badge
        if suitability == "Suitable":
            color = "#10B981"  # Green
            badge_icon = "✅"
        elif suitability == "Partially Suitable":
            color = "#F59E0B"  # Amber
            badge_icon = "⚠️"
        else:
            color = "#EF4444"  # Red
            badge_icon = "❌"

        # Metric Banner
        m_col1, m_col2, m_col3 = st.columns([1, 1, 2])
        with m_col1:
            st.metric("Matching Score", f"{score:.1f}%")
        with m_col2:
            st.markdown(f"""
            <div style="background-color: {color}20; border: 2px solid {color}; border-radius: 8px; padding: 10px; text-align: center; margin-top: 5px;">
                <span style="font-size: 1.2rem; font-weight: bold; color: {color};">
                    {badge_icon} {suitability}
                </span>
            </div>
            """, unsafe_allow_html=True)
        with m_col3:
            st.info(f"**Executive Summary:** {result['explanation']}")

        # Detailed Breakdowns
        tab1, tab2, tab3 = st.tabs(["🎯 Skills Breakdown", "📊 Experience & Education", "🔍 Raw JSON Payload"])

        with tab1:
            s_col1, s_col2 = st.columns(2)
            with s_col1:
                st.markdown("#### ✅ Matched Skills")
                matched = result["matched_skills"]
                if matched:
                    st.write(" ".join([f"`{m}`" for m in matched]))
                else:
                    st.write("*No direct skill overlap detected.*")

            with s_col2:
                st.markdown("#### ⚠️ Missing Mandatory Skills")
                missing = result["missing_mandatory_requirements"]
                if missing:
                    st.write(" ".join([f"`{m}`" for m in missing]))
                else:
                    st.write("*All mandatory skills detected in resume!*")

        with tab2:
            e_col1, e_col2 = st.columns(2)

            exp = result["experience_assessment"]
            with e_col1:
                st.markdown("#### ⏳ Experience Assessment")
                st.markdown(f"- **Candidate Experience:** `{exp['candidate_years']} yrs`" if exp['candidate_years'] is not None else "- **Candidate Experience:** `Unstated`")
                st.markdown(f"- **Required Experience:** `{exp['required_years']} yrs`" if exp['required_years'] is not None else "- **Required Experience:** `Not specified`")
                
                exp_badge_color = "#10B981" if exp["status"] == "Meets Requirement" else ("#F59E0B" if exp["status"] == "Missing Information" else "#EF4444")
                st.markdown(f"**Status:** <span style='color:{exp_badge_color}; font-weight:bold;'>{exp['status']}</span>", unsafe_allow_html=True)
                st.caption(exp["details"])

            qual = result["qualification_assessment"]
            with e_col2:
                st.markdown("#### 🎓 Qualification Assessment")
                st.markdown(f"- **Candidate Education:** `{qual['candidate_qualification'] or 'Unstated'}`")
                st.markdown(f"- **Required Education:** `{qual['required_qualification'] or 'Not specified'}`")
                
                qual_badge_color = "#10B981" if qual["status"] == "Meets Requirement" else ("#F59E0B" if qual["status"] == "Missing Information" else "#EF4444")
                st.markdown(f"**Status:** <span style='color:{qual_badge_color}; font-weight:bold;'>{qual['status']}</span>", unsafe_allow_html=True)
                st.caption(qual["details"])

        with tab3:
            st.json(result)
