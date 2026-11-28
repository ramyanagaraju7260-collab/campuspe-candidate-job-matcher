"""
tests/test_predict.py
=====================
Test suite for predict() function in predict.py.
Covers:
  - Exact dictionary key structure
  - json.dumps() serializability
  - Score bounds: 0 <= matching_score <= 100
  - Missing-info vs confirmed-mismatch distinction (experience & education)
  - Unseen job role and skill inference
  - Empty text and whitespace edge cases
"""

import json, pytest
from predict import predict

EXPECTED_TOP_KEYS = {
    "matching_score",
    "suitability",
    "matched_skills",
    "missing_mandatory_requirements",
    "experience_assessment",
    "qualification_assessment",
    "explanation",
}

EXPECTED_EXP_KEYS = {
    "candidate_years",
    "required_years",
    "status",
    "details",
}

EXPECTED_QUAL_KEYS = {
    "candidate_qualification",
    "required_qualification",
    "status",
    "details",
}


def test_exact_dictionary_keys_and_json_serializability():
    """Verify returned dictionary contains exact keys and is strictly JSON serializable."""
    resume = (
        "Experienced Backend Developer with 4 years of experience. "
        "Proficient in Python, SQL, REST APIs, Git, PostgreSQL. "
        "Education: Bachelor in Computer Science."
    )
    jd = (
        "Seeking a Software Engineer - Backend with 3+ years experience. "
        "Must have Python, SQL, REST APIs. Bachelor degree required."
    )

    result = predict(resume, jd)

    # Key validation
    assert set(result.keys()) == EXPECTED_TOP_KEYS, f"Mismatched keys: {set(result.keys()) ^ EXPECTED_TOP_KEYS}"
    assert set(result["experience_assessment"].keys()) == EXPECTED_EXP_KEYS
    assert set(result["qualification_assessment"].keys()) == EXPECTED_QUAL_KEYS

    # JSON serializability test
    serialized = json.dumps(result)
    deserialized = json.loads(serialized)
    assert deserialized["matching_score"] == result["matching_score"]
    assert deserialized["suitability"] in ["Suitable", "Partially Suitable", "Unsuitable"]


def test_matching_score_bounds_and_type():
    """Ensure matching_score is a float and 0.0 <= score <= 100.0."""
    test_cases = [
        # Strong match
        (
            "Senior DevOps Engineer with 6 years experience in Linux, Docker, CI/CD, AWS, Kubernetes. Bachelor degree.",
            "Looking for DevOps Engineer with 5+ years experience. Required: Linux, Docker, CI/CD, AWS. Bachelor required."
        ),
        # Severe mismatch
        (
            "Junior Graphic Designer with 1 year experience in Photoshop and Illustrator. High school diploma.",
            "Principal AI Scientist with 8+ years experience in Deep Learning, PyTorch, C++, PhD required."
        ),
        # Empty text
        ("", ""),
        ("   ", "   "),
    ]

    for resume, jd in test_cases:
        res = predict(resume, jd)
        score = res["matching_score"]
        assert isinstance(score, (float, int)), f"Score is not numeric: {type(score)}"
        assert 0.0 <= score <= 100.0, f"Score out of bounds: {score}"


def test_missing_info_vs_confirmed_mismatch():
    """
    Verify distinct handling of:
    - Missing experience/education (status == 'Missing Information')
    - Confirmed deficit (status == 'Confirmed Mismatch')
    - Satisfied requirements (status == 'Meets Requirement')
    """
    jd = (
        "We need a Data Analyst with 4+ years experience. "
        "Must have SQL, Excel, Python. Required education: Master."
    )

    # Case A: Missing experience & missing education (absence != mismatch)
    resume_missing = (
        "Self-taught enthusiastic professional skilled in SQL, Excel, and Python. "
        "Built multiple analytics projects."
    )
    res_missing = predict(resume_missing, jd)
    assert res_missing["experience_assessment"]["status"] == "Missing Information"
    assert res_missing["qualification_assessment"]["status"] == "Missing Information"

    # Case B: Confirmed mismatch (has 1 year, needs 4; has Diploma, needs Master)
    resume_mismatch = (
        "Junior Data Analyst with 1 year of experience in SQL and Excel. "
        "Holds a Diploma in IT."
    )
    res_mismatch = predict(resume_mismatch, jd)
    assert res_mismatch["experience_assessment"]["status"] == "Confirmed Mismatch"
    assert res_mismatch["qualification_assessment"]["status"] == "Confirmed Mismatch"
    assert res_mismatch["experience_assessment"]["candidate_years"] == 1
    assert res_mismatch["experience_assessment"]["required_years"] == 4

    # Case C: Meets requirement (has 5 years, needs 4; has Master)
    resume_meets = (
        "Senior Analyst with 5 years experience in SQL, Excel, Python, Tableau. "
        "Holds a Master degree in Statistics."
    )
    res_meets = predict(resume_meets, jd)
    assert res_meets["experience_assessment"]["status"] == "Meets Requirement"
    assert res_meets["qualification_assessment"]["status"] == "Meets Requirement"


def test_unseen_role_and_skills_inference():
    """Ensure graceful execution on completely novel roles and niche domain terminology."""
    unseen_resume = (
        "Quantum Computing Researcher with 3 years experience implementing VQE algorithms "
        "using Qiskit and PennyLane on superconducting qubits. Published in quantum error mitigation. "
        "Holds a Master in Quantum Physics."
    )
    unseen_jd = (
        "Quantum Software Developer with 2+ years experience. "
        "Must have Qiskit, Quantum Circuit Design, PennyLane, Python. Master degree."
    )

    result = predict(unseen_resume, unseen_jd)

    # Should not crash, must return valid structure
    assert result["suitability"] in ["Suitable", "Partially Suitable", "Unsuitable"]
    assert 0.0 <= result["matching_score"] <= 100.0
    assert isinstance(result["explanation"], str) and len(result["explanation"]) > 0


def test_pdf_extracted_whitespace_handling():
    """Simulate irregular linebreaks, excessive tabs, and PDF extraction artifacts."""
    messy_resume = """
    \n\n\n
    Frontend \t\t Developer \r\n with \n 3 \n years \t\t\t experience.
    Skills: \n React, \t JavaScript, \n HTML, CSS. \n
    Education: \t\t Bachelor \n Degree.
    \n\n
    """
    messy_jd = """
    \r\n Role: Frontend Engineer \n Experience: 2+ \t yrs.
    Requirements: \n React, JavaScript. \t Bachelor required.
    """

    res = predict(messy_resume, messy_jd)
    assert res["experience_assessment"]["candidate_years"] == 3
    assert res["experience_assessment"]["required_years"] == 2
    assert res["experience_assessment"]["status"] == "Meets Requirement"
    assert res["suitability"] == "Suitable"
    assert res["matching_score"] > 70.0
