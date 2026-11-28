"""
dataset_builder.py
==================
Generates a synthetic dataset of 1,500 resume–JD pairs across 6+ job domains
with realistic edge cases and documented ground-truth suitability labels.

Labels
------
0 – Unsuitable   : major mismatch in domain, skills, or experience
1 – Partially Suitable : some relevant skills but significant gaps
2 – Suitable     : strong alignment in skills, experience, and education

Edge cases deliberately injected:
  • Missing experience / education fields
  • Keyword-stuffed resumes (many buzzwords, 0 yrs exp) applying to senior roles
  • Cross-domain mismatches (e.g., frontend dev applying to DevOps)
  • Overqualified profiles
  • Partial skill overlaps
"""

import os, random, itertools, textwrap, hashlib
import pandas as pd
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Domain definitions ───────────────────────────────────────────────────────
DOMAINS = {
    "AI/ML": {
        "titles": ["Machine Learning Engineer", "AI Research Scientist",
                    "Deep Learning Engineer", "NLP Engineer"],
        "mandatory_skills": ["Python", "Machine Learning", "Deep Learning",
                             "TensorFlow", "PyTorch"],
        "optional_skills": ["NLP", "Computer Vision", "MLOps", "Kubernetes",
                            "SQL", "Spark", "Docker", "AWS", "GCP",
                            "Scikit-learn", "Hugging Face", "LLMs"],
        "min_exp": (2, 8),
        "edu_levels": ["Bachelor", "Master", "PhD"],
    },
    "Backend": {
        "titles": ["Backend Developer", "Software Engineer – Backend",
                    "Java Developer", "Go Developer"],
        "mandatory_skills": ["Python", "SQL", "REST APIs", "Git"],
        "optional_skills": ["Java", "Go", "Node.js", "PostgreSQL", "MongoDB",
                            "Redis", "Docker", "Kubernetes", "CI/CD",
                            "Microservices", "RabbitMQ", "Kafka"],
        "min_exp": (1, 7),
        "edu_levels": ["Diploma", "Bachelor", "Master"],
    },
    "Frontend": {
        "titles": ["Frontend Developer", "React Developer",
                    "UI Engineer", "Full-Stack Developer"],
        "mandatory_skills": ["JavaScript", "HTML", "CSS", "React"],
        "optional_skills": ["TypeScript", "Vue.js", "Angular", "Next.js",
                            "Webpack", "GraphQL", "Tailwind CSS", "Figma",
                            "Jest", "Cypress", "Redux", "SASS"],
        "min_exp": (1, 6),
        "edu_levels": ["Diploma", "Bachelor", "Master"],
    },
    "Data Analyst": {
        "titles": ["Data Analyst", "Business Analyst",
                    "BI Analyst", "Analytics Engineer"],
        "mandatory_skills": ["SQL", "Excel", "Python", "Data Visualization"],
        "optional_skills": ["Tableau", "Power BI", "R", "Statistics",
                            "A/B Testing", "Google Analytics", "Looker",
                            "dbt", "Airflow", "Pandas"],
        "min_exp": (0, 5),
        "edu_levels": ["Bachelor", "Master"],
    },
    "DevOps": {
        "titles": ["DevOps Engineer", "SRE", "Platform Engineer",
                    "Cloud Engineer"],
        "mandatory_skills": ["Linux", "Docker", "CI/CD", "AWS"],
        "optional_skills": ["Kubernetes", "Terraform", "Ansible", "Jenkins",
                            "GCP", "Azure", "Prometheus", "Grafana",
                            "Bash", "Python", "Helm", "ArgoCD"],
        "min_exp": (2, 8),
        "edu_levels": ["Diploma", "Bachelor", "Master"],
    },
    "Product/QA": {
        "titles": ["Product Manager", "QA Engineer",
                    "Test Automation Engineer", "SDET"],
        "mandatory_skills": ["Agile", "JIRA", "Test Planning",
                             "Communication"],
        "optional_skills": ["Selenium", "Cypress", "Postman",
                            "SQL", "Python", "API Testing", "Performance Testing",
                            "User Research", "Roadmapping", "Figma",
                            "A/B Testing", "Confluence"],
        "min_exp": (1, 7),
        "edu_levels": ["Bachelor", "Master"],
    },
}

EDU_ORDER = {"None": 0, "Diploma": 1, "Bachelor": 2, "Master": 3, "PhD": 4}

RESUME_TEMPLATES = [
    "Experienced {title} with {exp} years of hands-on experience. "
    "Skills include {skills}. Education: {edu}.",

    "Results-driven professional specializing in {skills}. "
    "{exp} years in the industry. Holds a {edu} degree.",

    "{edu} graduate with {exp} years building production systems. "
    "Core competencies: {skills}. Passionate about {domain} solutions.",

    "Seasoned {title} ({exp}+ yrs). Technical toolkit: {skills}. "
    "Academic background: {edu}. Open to {domain} roles.",
]

JD_TEMPLATES = [
    "We are looking for a {title} with {req_exp}+ years of experience. "
    "Required skills: {req_skills}. Nice-to-have: {opt_skills}. "
    "Minimum education: {edu}.",

    "Join our team as a {title}! You should have {req_exp}+ years and "
    "proficiency in {req_skills}. Bonus: {opt_skills}. {edu} required.",

    "Role: {title}. Experience: {req_exp}+ years. Must-have: {req_skills}. "
    "Preferred: {opt_skills}. Education requirement: {edu} or higher.",
]

KEYWORD_STUFF_SKILLS = [
    "Python", "Java", "React", "Machine Learning", "Deep Learning",
    "Docker", "Kubernetes", "AWS", "SQL", "TensorFlow", "PyTorch",
    "NLP", "Computer Vision", "Blockchain", "DevOps", "CI/CD",
    "Microservices", "GraphQL", "TypeScript", "Go", "Rust",
    "Data Science", "Big Data", "Spark", "Hadoop", "LLMs",
]


def _make_id(prefix: str, idx: int) -> str:
    return f"{prefix}_{idx:04d}"


def _build_jd(domain: str, cfg: dict, jd_idx: int):
    """Return (job_id, title, jd_text, req_skills, opt_skills, req_exp, req_edu)."""
    title = random.choice(cfg["titles"])
    req_exp = random.randint(*cfg["min_exp"])
    req_skills = cfg["mandatory_skills"][:]
    n_opt = random.randint(1, min(4, len(cfg["optional_skills"])))
    opt_skills = random.sample(cfg["optional_skills"], n_opt)
    req_edu = random.choice(cfg["edu_levels"])

    jd_text = random.choice(JD_TEMPLATES).format(
        title=title, req_exp=req_exp,
        req_skills=", ".join(req_skills),
        opt_skills=", ".join(opt_skills),
        edu=req_edu,
    )
    job_id = _make_id("JOB", jd_idx)
    return job_id, title, jd_text, req_skills, opt_skills, req_exp, req_edu


def _build_resume(domain, cfg, jd_req_skills, jd_opt_skills, jd_req_exp,
                  jd_req_edu, label, resume_idx, edge_case="normal"):
    """Create a single resume text + metadata tuple."""
    # Determine candidate attributes based on desired label & edge case
    if edge_case == "keyword_stuff":
        # Many buzzwords but 0 experience
        cand_skills = random.sample(KEYWORD_STUFF_SKILLS,
                                    random.randint(12, 20))
        cand_exp = 0
        cand_edu = random.choice(["None", "Diploma", "Bachelor"])
        cand_domain = domain
    elif edge_case == "cross_domain":
        other = random.choice([d for d in DOMAINS if d != domain])
        other_cfg = DOMAINS[other]
        cand_skills = other_cfg["mandatory_skills"][:] + random.sample(
            other_cfg["optional_skills"], min(3, len(other_cfg["optional_skills"])))
        cand_exp = random.randint(1, 5)
        cand_edu = random.choice(other_cfg["edu_levels"])
        cand_domain = other
    elif edge_case == "missing_exp":
        overlap = random.randint(1, len(jd_req_skills))
        cand_skills = random.sample(jd_req_skills, overlap)
        cand_exp = None  # missing
        cand_edu = random.choice(cfg["edu_levels"])
        cand_domain = domain
    elif edge_case == "missing_edu":
        overlap = random.randint(2, len(jd_req_skills))
        cand_skills = random.sample(jd_req_skills, overlap) + random.sample(
            jd_opt_skills, min(2, len(jd_opt_skills)))
        cand_exp = random.randint(max(0, jd_req_exp - 2), jd_req_exp + 3)
        cand_edu = None  # missing
        cand_domain = domain
    elif edge_case == "overqualified":
        cand_skills = jd_req_skills + jd_opt_skills + random.sample(
            KEYWORD_STUFF_SKILLS, 3)
        cand_skills = list(set(cand_skills))
        cand_exp = jd_req_exp + random.randint(5, 12)
        cand_edu = "PhD" if EDU_ORDER.get(jd_req_edu, 2) < 4 else "Master"
        cand_domain = domain
    else:
        # Normal — tune overlap to match label
        if label == 2:  # suitable
            n_match = len(jd_req_skills)
            cand_skills = jd_req_skills[:] + random.sample(
                jd_opt_skills, min(random.randint(1, 3), len(jd_opt_skills)))
            cand_exp = jd_req_exp + random.randint(0, 3)
            cand_edu = jd_req_edu
        elif label == 1:  # partial
            n_match = max(1, len(jd_req_skills) - random.randint(1, 2))
            cand_skills = random.sample(jd_req_skills, n_match)
            if random.random() < 0.5:
                cand_skills += random.sample(
                    jd_opt_skills, min(1, len(jd_opt_skills)))
            cand_exp = max(0, jd_req_exp - random.randint(1, 3))
            cand_edu_options = [e for e in cfg["edu_levels"]
                                if EDU_ORDER[e] >= EDU_ORDER[jd_req_edu] - 1]
            cand_edu = random.choice(cand_edu_options) if cand_edu_options else jd_req_edu
        else:  # unsuitable
            n_match = random.randint(0, max(0, len(jd_req_skills) - 2))
            cand_skills = random.sample(jd_req_skills, n_match) if n_match else []
            cand_exp = max(0, jd_req_exp - random.randint(3, 6))
            lower_edus = [e for e in EDU_ORDER
                          if EDU_ORDER[e] < EDU_ORDER.get(jd_req_edu, 2)]
            cand_edu = random.choice(lower_edus) if lower_edus else "None"
        cand_domain = domain

    # Build resume text
    title = random.choice(cfg["titles"])
    exp_str = str(cand_exp) if cand_exp is not None else ""
    edu_str = cand_edu if cand_edu is not None else ""
    skills_str = ", ".join(cand_skills) if cand_skills else "N/A"

    if edge_case == "missing_exp":
        resume_text = (f"{edu_str} graduate skilled in {skills_str}. "
                       f"Passionate about {cand_domain} work.")
    elif edge_case == "missing_edu":
        resume_text = (f"Professional with {exp_str} years of experience. "
                       f"Skills: {skills_str}. Looking for {cand_domain} roles.")
    elif edge_case == "keyword_stuff":
        resume_text = (f"Dynamic professional. Skills: {skills_str}. "
                       f"Eager to contribute to {cand_domain} initiatives. "
                       f"Keywords: {', '.join(random.sample(KEYWORD_STUFF_SKILLS, 15))}.")
    else:
        resume_text = random.choice(RESUME_TEMPLATES).format(
            title=title, exp=exp_str, skills=skills_str,
            edu=edu_str, domain=cand_domain,
        )

    resume_id = _make_id("RES", resume_idx)
    skill_overlap = len(set(cand_skills) & set(jd_req_skills)) / max(len(jd_req_skills), 1)
    missing_mandatory = [s for s in jd_req_skills if s not in cand_skills]
    matched = [s for s in jd_req_skills if s in cand_skills]

    return {
        "resume_id": resume_id,
        "resume_text": resume_text,
        "candidate_skills": "|".join(cand_skills),
        "candidate_exp_years": cand_exp,
        "candidate_education": cand_edu,
        "candidate_domain": cand_domain,
        "matched_skills": "|".join(matched),
        "missing_mandatory_skills": "|".join(missing_mandatory),
        "skill_overlap_ratio": round(skill_overlap, 3),
        "edge_case_type": edge_case,
        "resume_word_count": len(resume_text.split()),
    }


def generate_dataset(n_total: int = 1500) -> pd.DataFrame:
    """Main generation loop."""
    records = []
    jd_idx = 0
    resume_idx = 0
    domain_list = list(DOMAINS.keys())

    # Allocate counts
    n_per_domain = n_total // len(domain_list)
    remainder = n_total % len(domain_list)

    for di, domain in enumerate(domain_list):
        cfg = DOMAINS[domain]
        n_domain = n_per_domain + (1 if di < remainder else 0)

        # Edge-case allocation (~25% of domain samples)
        n_edge = max(1, n_domain // 4)
        n_normal = n_domain - n_edge

        # Normal samples (balanced labels)
        for i in range(n_normal):
            label = i % 3
            jd_idx += 1
            job_id, title, jd_text, req_skills, opt_skills, req_exp, req_edu = \
                _build_jd(domain, cfg, jd_idx)
            resume_idx += 1
            rec = _build_resume(domain, cfg, req_skills, opt_skills,
                                req_exp, req_edu, label, resume_idx)
            rec.update({
                "job_id": job_id,
                "job_title": title,
                "job_description": jd_text,
                "required_skills": "|".join(req_skills),
                "optional_skills": "|".join(opt_skills),
                "required_exp_years": req_exp,
                "required_education": req_edu,
                "role_category": domain,
                "suitability_label": label,
            })
            records.append(rec)

        # Edge cases
        edge_types = ["keyword_stuff", "cross_domain", "missing_exp",
                      "missing_edu", "overqualified"]
        for i in range(n_edge):
            edge = edge_types[i % len(edge_types)]
            jd_idx += 1
            job_id, title, jd_text, req_skills, opt_skills, req_exp, req_edu = \
                _build_jd(domain, cfg, jd_idx)

            # Assign label based on edge-case logic
            if edge == "keyword_stuff":
                label = 0  # 0 exp → unsuitable
            elif edge == "cross_domain":
                label = 0
            elif edge == "missing_exp":
                label = 1  # partial — info missing, not necessarily bad
            elif edge == "missing_edu":
                label = 1
            elif edge == "overqualified":
                label = 2  # still suitable (overqualified ≠ unsuitable)
            else:
                label = random.randint(0, 2)

            resume_idx += 1
            rec = _build_resume(domain, cfg, req_skills, opt_skills,
                                req_exp, req_edu, label, resume_idx, edge)
            rec.update({
                "job_id": job_id,
                "job_title": title,
                "job_description": jd_text,
                "required_skills": "|".join(req_skills),
                "optional_skills": "|".join(opt_skills),
                "required_exp_years": req_exp,
                "required_education": req_edu,
                "role_category": domain,
                "suitability_label": label,
            })
            records.append(rec)

    df = pd.DataFrame(records)
    # Shuffle
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    return df


def write_dataset_notes(df: pd.DataFrame, out_dir: str):
    """Write DATASET_NOTES.md documenting assumptions and biases."""
    label_dist = df["suitability_label"].value_counts().sort_index()
    domain_dist = df["role_category"].value_counts()
    edge_dist = df["edge_case_type"].value_counts()

    notes = textwrap.dedent(f"""\
    # Dataset Notes — Candidate-Job Suitability

    ## Overview
    - **Total samples**: {len(df)}
    - **Domains**: {', '.join(df['role_category'].unique())}
    - **Label distribution**:
      - 0 (Unsuitable): {label_dist.get(0, 0)}
      - 1 (Partially Suitable): {label_dist.get(1, 0)}
      - 2 (Suitable): {label_dist.get(2, 0)}

    ## Labelling Rules
    1. **Suitable (2)**: Candidate meets ≥90% mandatory skills, experience ≥ required,
       and education ≥ required level.
    2. **Partially Suitable (1)**: Candidate matches 40-89% mandatory skills OR
       has minor experience/education gaps. Missing fields (experience or education)
       default here because absence ≠ confirmed mismatch.
    3. **Unsuitable (0)**: <40% skill overlap, large experience deficit (≥3 yrs),
       or complete domain mismatch.

    ## Edge Cases Injected
    {edge_dist.to_string()}

    - **keyword_stuff**: Resumes packed with 12-20 buzzwords but 0 years experience,
      targeting senior roles → labelled Unsuitable.
    - **cross_domain**: Candidate from a different domain entirely → Unsuitable.
    - **missing_exp**: Experience field is NULL; skills partially match → Partial.
    - **missing_edu**: Education field is NULL; experience & skills decent → Partial.
    - **overqualified**: Far exceeds requirements → labelled Suitable
      (overqualification is not penalised in this schema).

    ## Synthetic Biases & Limitations
    - Skills are drawn from a fixed vocabulary; real resumes use varied phrasing.
    - Resume text is template-based and lacks narrative diversity.
    - Experience years are integers; real resumes have fractional years.
    - No geographic, demographic, or salary features (intentionally excluded).
    - Domain boundaries are hard; real-world roles often span domains.
    - Label assignment follows deterministic rules ⇒ noise is minimal compared
      to real human annotation.

    ## Reproducibility
    - Random seed: {SEED}
    - Generation script: `src/dataset_builder.py`
    """)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "DATASET_NOTES.md"), "w", encoding="utf-8") as f:
        f.write(notes)
    print(f"[✓] DATASET_NOTES.md saved to {out_dir}")


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
    os.makedirs(out_dir, exist_ok=True)

    print("Generating dataset …")
    df = generate_dataset(1500)

    csv_path = os.path.join(out_dir, "dataset.csv")
    df.to_csv(csv_path, index=False)
    print(f"[✓] Saved {len(df)} rows → {csv_path}")

    # Domain + label summary
    print("\n── Label distribution by domain ──")
    print(df.groupby("role_category")["suitability_label"]
            .value_counts().unstack(fill_value=0))

    print(f"\n── Edge-case breakdown ──")
    print(df["edge_case_type"].value_counts())

    # Write documentation
    notes_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    write_dataset_notes(df, notes_dir)

    print("\nDone ✓")


if __name__ == "__main__":
    main()
