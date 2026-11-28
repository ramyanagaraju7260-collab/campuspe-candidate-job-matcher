"""
predict.py
==========
Production inference module for candidate-job suitability evaluation.
Exposes:
    predict(resume: str, job_description: str) -> dict
"""

import os, re, json, warnings
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

# ── Global Model Cache ────────────────────────────────────────────────────────
_MODEL_CACHE = {
    "model": None,
    "model_name": None,
    "feature_columns": None,
    "tfidf_vectorizer": None,
    "st_model": None,
    "medians": {
        "candidate_exp_years_feat": 3.0,
        "required_exp_years_feat": 4.0,
        "experience_gap": 0.0,
    }
}

# ── Domain Skills Vocabulary ──────────────────────────────────────────────────
KNOWN_SKILLS = [
    # AI / ML
    "python", "machine learning", "deep learning", "tensorflow", "pytorch",
    "scikit-learn", "nlp", "computer vision", "llms", "hugging face", "mlops",
    "keras", "xgboost", "lightgbm", "opencv", "spacy", "bert",
    # Backend & Systems
    "sql", "rest apis", "git", "java", "go", "golang", "c++", "c#", "rust",
    "node.js", "postgresql", "mongodb", "redis", "mysql", "microservices",
    "rabbitmq", "kafka", "graphql", "django", "fastapi", "flask", "spring boot",
    # Frontend
    "javascript", "html", "css", "react", "typescript", "vue.js", "vue",
    "angular", "next.js", "webpack", "tailwind css", "tailwind", "figma",
    "redux", "sass", "bootstrap", "jest", "cypress",
    # Data & Analytics
    "excel", "data visualization", "tableau", "power bi", "r", "statistics",
    "a/b testing", "google analytics", "looker", "dbt", "airflow", "pandas",
    "numpy", "spark", "hadoop", "big data", "etl", "data modeling",
    # DevOps & Cloud
    "linux", "docker", "ci/cd", "aws", "kubernetes", "terraform", "ansible",
    "jenkins", "gcp", "azure", "prometheus", "grafana", "bash", "helm",
    "argocd", "cloudformation",
    # QA & Product
    "agile", "jira", "test planning", "communication", "selenium", "postman",
    "api testing", "performance testing", "user research", "roadmapping",
    "confluence", "scrum", "manual testing", "qa automation", "sdet"
]

EDU_LEVELS = {
    "none": 0, "diploma": 1, "associate": 1,
    "bachelor": 2, "bachelors": 2, "btech": 2, "b.tech": 2, "be": 2, "b.e": 2, "bs": 2, "b.s": 2, "degree": 2,
    "master": 3, "masters": 3, "mtech": 3, "m.tech": 3, "ms": 3, "m.s": 3, "msc": 3, "mba": 3,
    "phd": 4, "ph.d": 4, "doctorate": 4
}

EDU_NAMES = {
    0: "None",
    1: "Diploma",
    2: "Bachelor's",
    3: "Master's",
    4: "PhD"
}


def _clean_text(text: str) -> str:
    """Normalize whitespace and newlines from raw string or PDF extracted text."""
    if not text:
        return ""
    text = re.sub(r'[\r\n\t]+', ' ', str(text))
    text = re.sub(r'\s{2,}', ' ', text)
    return text.strip()


def _extract_skills(text: str) -> set:
    """Extract recognized skills present in text using boundary matching."""
    if not text:
        return set()
    cleaned = text.lower()
    found = set()
    for skill in KNOWN_SKILLS:
        # Match whole word/phrase
        pattern = r'(?<![a-zA-Z0-9_\-\./])' + re.escape(skill) + r'(?![a-zA-Z0-9_\-\./])'
        if re.search(pattern, cleaned):
            found.add(skill)
    return found


def _extract_years(text: str):
    """Extract integer years of experience from text."""
    if not text:
        return None
    cleaned = text.lower()
    # Match patterns like '5 years', '5+ yrs', 'with 3 years', 'experience: 4 years'
    matches = re.findall(r'(\d{1,2})\+?\s*(?:years?|yrs?)(?:\s+(?:of\s+)?experience)?', cleaned)
    if matches:
        return int(matches[0])
    exp_matches = re.findall(r'experience\s*[:\-]?\s*(\d{1,2})\+?', cleaned)
    if exp_matches:
        return int(exp_matches[0])
    return None


def _extract_edu(text: str):
    """Return (highest_education_level: int, qualification_name: str or None)."""
    if not text:
        return 0, None
    cleaned = text.lower()
    best_level = 0
    best_name = None
    for token, level in EDU_LEVELS.items():
        pattern = r'(?<![a-zA-Z0-9])' + re.escape(token) + r'(?![a-zA-Z0-9])'
        if re.search(pattern, cleaned) and level > best_level:
            best_level = level
            best_name = EDU_NAMES.get(level, token.title())
    return best_level, best_name


def _get_model_artifacts():
    """Load model artifacts and SentenceTransformer into memory once."""
    if _MODEL_CACHE["model"] is None:
        root_dir = os.path.abspath(os.path.dirname(__file__))
        model_path = os.path.join(root_dir, "models", "best_model.joblib")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at: {model_path}")
        
        artifact = joblib.load(model_path)
        _MODEL_CACHE["model"] = artifact["model"]
        _MODEL_CACHE["model_name"] = artifact.get("model_name", "Logistic Regression")
        _MODEL_CACHE["feature_columns"] = artifact["feature_columns"]
        _MODEL_CACHE["tfidf_vectorizer"] = artifact["tfidf_vectorizer"]

        # Sentence Transformer (local/offline)
        from sentence_transformers import SentenceTransformer
        _MODEL_CACHE["st_model"] = SentenceTransformer("all-MiniLM-L6-v2")

    return _MODEL_CACHE


def predict(resume: str, job_description: str) -> dict:
    """
    Evaluate candidate resume against job description.

    Parameters
    ----------
    resume : str
        Plain text or extracted text from a candidate's resume.
    job_description : str
        Plain text of the target job description.

    Returns
    -------
    dict
        JSON-serializable prediction result matching exact requirements.
    """
    clean_res = _clean_text(resume)
    clean_jd = _clean_text(job_description)

    # Empty text guard
    if not clean_res or not clean_jd:
        return {
            "matching_score": 0.0,
            "suitability": "Unsuitable",
            "matched_skills": [],
            "missing_mandatory_requirements": [],
            "experience_assessment": {
                "candidate_years": None,
                "required_years": None,
                "status": "Missing Information",
                "details": "Resume or Job Description text is empty."
            },
            "qualification_assessment": {
                "candidate_qualification": None,
                "required_qualification": None,
                "status": "Missing Information",
                "details": "Resume or Job Description text is empty."
            },
            "explanation": "Cannot perform evaluation: empty resume or job description provided."
        }

    # Extract Skills
    res_skills = _extract_skills(clean_res)
    jd_skills = _extract_skills(clean_jd)

    matched = sorted(list(res_skills & jd_skills))
    missing_mandatory = sorted(list(jd_skills - res_skills))

    # Fallback if JD has specific skills not in common vocabulary
    n_jd_skills = max(len(jd_skills), 1)
    skill_overlap_ratio = len(matched) / n_jd_skills
    mandatory_coverage = skill_overlap_ratio
    optional_coverage = skill_overlap_ratio
    total_skill_coverage = skill_overlap_ratio

    # Experience Extraction
    cand_years = _extract_years(clean_res)
    req_years = _extract_years(clean_jd)
    missing_exp_flag = 1 if cand_years is None else 0

    if cand_years is not None and req_years is not None:
        exp_gap = float(cand_years - req_years)
        if cand_years >= req_years:
            exp_status = "Meets Requirement"
            exp_details = f"Candidate has {cand_years} years of experience, meeting the required {req_years} years."
        else:
            exp_status = "Confirmed Mismatch"
            deficit = req_years - cand_years
            exp_details = f"Candidate has {cand_years} years of experience, falling short of the required {req_years} years by {deficit} year(s)."
    elif cand_years is None and req_years is not None:
        exp_gap = 0.0
        exp_status = "Missing Information"
        exp_details = f"Resume does not state years of experience (JD requires {req_years} years)."
    elif cand_years is not None and req_years is None:
        exp_gap = 0.0
        exp_status = "Meets Requirement"
        exp_details = f"Candidate has {cand_years} years of experience (no minimum required by JD)."
    else:
        exp_gap = 0.0
        exp_status = "Missing Information"
        exp_details = "Neither resume nor JD specifies explicit years of experience."

    # Education Extraction
    cand_edu_level, cand_edu_name = _extract_edu(clean_res)
    req_edu_level, req_edu_name = _extract_edu(clean_jd)
    missing_edu_flag = 1 if cand_edu_level == 0 else 0
    edu_gap = cand_edu_level - req_edu_level

    if cand_edu_level > 0 and req_edu_level > 0:
        if cand_edu_level >= req_edu_level:
            qual_status = "Meets Requirement"
            qual_details = f"Candidate holds {cand_edu_name}, which meets or exceeds the required {req_edu_name}."
        else:
            qual_status = "Confirmed Mismatch"
            qual_details = f"Candidate holds {cand_edu_name}, which is below the required {req_edu_name}."
    elif cand_edu_level == 0 and req_edu_level > 0:
        qual_status = "Missing Information"
        qual_details = f"Resume does not mention degree or qualification (JD specifies {req_edu_name})."
    elif cand_edu_level > 0 and req_edu_level == 0:
        qual_status = "Meets Requirement"
        qual_details = f"Candidate holds {cand_edu_name} (no specific degree required by JD)."
    else:
        qual_status = "Missing Information"
        qual_details = "No educational degree specified in resume or job description."

    # Text length counts
    res_wc = len(clean_res.split())
    jd_wc = len(clean_jd.split())

    # Cosine similarities
    cache = _get_model_artifacts()
    tfidf = cache["tfidf_vectorizer"]
    st = cache["st_model"]

    # TF-IDF Cosine Sim
    res_tfidf = tfidf.transform([clean_res])
    jd_tfidf = tfidf.transform([clean_jd])
    tfidf_sim = float(sk_cosine(res_tfidf, jd_tfidf)[0, 0])

    # Semantic Embedding Cosine Sim
    res_emb = st.encode([clean_res], show_progress_bar=False)
    jd_emb = st.encode([clean_jd], show_progress_bar=False)
    st_sim = float(sk_cosine(res_emb, jd_emb)[0, 0])

    # Feature Dict ordered exactly as training feature columns
    feat_dict = {
        "n_matched_skills": len(matched),
        "n_missing_mandatory": len(missing_mandatory),
        "skill_overlap_ratio": float(skill_overlap_ratio),
        "mandatory_coverage": float(mandatory_coverage),
        "optional_coverage": float(optional_coverage),
        "total_skill_coverage": float(total_skill_coverage),
        "candidate_exp_years_feat": float(cand_years if cand_years is not None else cache["medians"]["candidate_exp_years_feat"]),
        "required_exp_years_feat": float(req_years if req_years is not None else cache["medians"]["required_exp_years_feat"]),
        "experience_gap": float(exp_gap if cand_years is not None and req_years is not None else cache["medians"]["experience_gap"]),
        "missing_experience_flag": int(missing_exp_flag),
        "candidate_edu_level": int(cand_edu_level),
        "required_edu_level": int(req_edu_level),
        "education_gap": int(edu_gap),
        "missing_education_flag": int(missing_edu_flag),
        "resume_word_count": int(res_wc),
        "jd_word_count": int(jd_wc),
        "tfidf_cosine_sim": float(tfidf_sim),
        "st_cosine_sim": float(st_sim),
    }

    feature_cols = cache["feature_columns"]
    feature_vector = np.array([[feat_dict[col] for col in feature_cols]], dtype=np.float32)

    # Predict Probabilities
    model = cache["model"]
    probs = model.predict_proba(feature_vector)[0]
    p0, p1, p2 = float(probs[0]), float(probs[1]), float(probs[2])

    # Weighted Matching Score: 100 * (0.0 * P(0) + 0.5 * P(1) + 1.0 * P(2))
    matching_score = round(float(100.0 * (0.0 * p0 + 0.5 * p1 + 1.0 * p2)), 2)
    # Ensure bounds [0, 100]
    matching_score = max(0.0, min(100.0, matching_score))

    label_idx = int(np.argmax(probs))
    label_names = {0: "Unsuitable", 1: "Partially Suitable", 2: "Suitable"}
    suitability = label_names.get(label_idx, "Unsuitable")

    # Generate Human-Readable Explanation
    parts = []
    if suitability == "Suitable":
        parts.append(f"Candidate is a strong match with an overall suitability score of {matching_score:.1f}/100.")
    elif suitability == "Partially Suitable":
        parts.append(f"Candidate is partially suitable with a score of {matching_score:.1f}/100.")
    else:
        parts.append(f"Candidate is currently unsuitable for this role with a score of {matching_score:.1f}/100.")

    # Skills summary
    if matched:
        parts.append(f"Matched {len(matched)} key skill(s): {', '.join(matched)}.")
    if missing_mandatory:
        parts.append(f"Missing {len(missing_mandatory)} required skill(s): {', '.join(missing_mandatory)}.")

    # Experience distinction (missing vs confirmed mismatch)
    if exp_status == "Confirmed Mismatch":
        parts.append(f"Experience mismatch: {exp_details}")
    elif exp_status == "Missing Information":
        parts.append(f"Experience notice: {exp_details}")
    elif exp_status == "Meets Requirement" and req_years is not None:
        parts.append(f"Experience confirmed: {exp_details}")

    # Education distinction
    if qual_status == "Confirmed Mismatch":
        parts.append(f"Qualification mismatch: {qual_details}")
    elif qual_status == "Missing Information":
        parts.append(f"Qualification notice: {qual_details}")

    # Keyword stuffing check
    if res_wc > 60 and cand_years == 0 and req_years and req_years >= 3:
        parts.append("Warning: Resume contains high keyword density with 0 years verifiable experience.")

    explanation = " ".join(parts)

    return {
        "matching_score": matching_score,
        "suitability": suitability,
        "matched_skills": [s.title() for s in matched],
        "missing_mandatory_requirements": [s.title() for s in missing_mandatory],
        "experience_assessment": {
            "candidate_years": cand_years,
            "required_years": req_years,
            "status": exp_status,
            "details": exp_details,
        },
        "qualification_assessment": {
            "candidate_qualification": cand_edu_name,
            "required_qualification": req_edu_name,
            "status": qual_status,
            "details": qual_details,
        },
        "explanation": explanation,
    }


if __name__ == "__main__":
    sample_res = (
        "Experienced Machine Learning Engineer with 5 years of hands-on experience. "
        "Skills include Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, Docker. "
        "Education: Master degree in Computer Science."
    )
    sample_jd = (
        "We are looking for a Machine Learning Engineer with 4+ years of experience. "
        "Required skills: Python, Machine Learning, Deep Learning, PyTorch. "
        "Minimum education: Bachelor degree or higher."
    )
    res = predict(sample_res, sample_jd)
    print(json.dumps(res, indent=2))
