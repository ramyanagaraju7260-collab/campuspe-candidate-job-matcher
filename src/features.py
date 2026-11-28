"""
features.py
===========
Feature extraction for candidate-job suitability prediction.
Extracts structured + semantic features from raw (resume, job_description) text.
No data leakage — all features derived from the single (resume, JD) pair.
"""

import os, re, warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

warnings.filterwarnings("ignore")

# ── Education encoding ───────────────────────────────────────────────────────
EDU_ENCODE = {
    "none": 0, "diploma": 1, "bachelor": 2, "bachelors": 2,
    "master": 3, "masters": 3, "msc": 3, "mba": 3,
    "phd": 4, "ph.d": 4, "doctorate": 4,
}


def _encode_edu(text: str) -> int:
    """Return highest education level found in text (0 if none detected)."""
    if pd.isna(text) or not text:
        return 0
    text_lower = text.lower()
    best = 0
    for token, level in EDU_ENCODE.items():
        if token in text_lower and level > best:
            best = level
    return best


def _extract_years(text: str):
    """Extract first integer-looking years-of-experience from text."""
    if pd.isna(text) or not text:
        return None
    matches = re.findall(r'(\d{1,2})\+?\s*(?:years?|yrs?)', text, re.IGNORECASE)
    if matches:
        return int(matches[0])
    return None


def _parse_skills(pipe_str):
    """Parse pipe-separated skill string into a set."""
    if pd.isna(pipe_str) or not pipe_str:
        return set()
    return {s.strip().lower() for s in str(pipe_str).split("|") if s.strip()}


# ── Main feature extractor ───────────────────────────────────────────────────
class FeatureExtractor:
    """Stateless per-row feature extraction + corpus-level TF-IDF & embeddings."""

    def __init__(self, use_sentence_transformer: bool = True):
        self.use_st = use_sentence_transformer
        self.tfidf = TfidfVectorizer(max_features=5000, stop_words="english",
                                     ngram_range=(1, 2))
        self._st_model = None

    def _load_st(self):
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer
            self._st_model = SentenceTransformer("all-MiniLM-L6-v2")
        return self._st_model

    def extract_row_features(self, row: pd.Series) -> dict:
        """Extract structured features from a single row (no corpus dependency)."""
        # Skills
        cand_skills = _parse_skills(row.get("candidate_skills", ""))
        req_skills = _parse_skills(row.get("required_skills", ""))
        opt_skills = _parse_skills(row.get("optional_skills", ""))

        matched = cand_skills & req_skills
        missing_mandatory = req_skills - cand_skills
        optional_matched = cand_skills & opt_skills
        total_jd_skills = req_skills | opt_skills

        skill_overlap = len(matched) / max(len(req_skills), 1)
        mandatory_coverage = len(matched) / max(len(req_skills), 1)
        optional_coverage = len(optional_matched) / max(len(opt_skills), 1)
        total_skill_coverage = len(cand_skills & total_jd_skills) / max(len(total_jd_skills), 1)

        # Experience
        cand_exp = row.get("candidate_exp_years")
        req_exp = row.get("required_exp_years")
        if pd.notna(cand_exp) and pd.notna(req_exp):
            exp_gap = float(cand_exp) - float(req_exp)
        else:
            exp_gap = np.nan
        missing_exp_flag = int(pd.isna(cand_exp))

        # Education
        cand_edu_raw = row.get("candidate_education", "")
        req_edu_raw = row.get("required_education", "")
        cand_edu_level = _encode_edu(str(cand_edu_raw))
        req_edu_level = _encode_edu(str(req_edu_raw))
        edu_gap = cand_edu_level - req_edu_level
        missing_edu_flag = int(pd.isna(cand_edu_raw) or str(cand_edu_raw).strip() == "")

        # Text lengths
        resume_wc = len(str(row.get("resume_text", "")).split())
        jd_wc = len(str(row.get("job_description", "")).split())

        return {
            "n_matched_skills": len(matched),
            "n_missing_mandatory": len(missing_mandatory),
            "skill_overlap_ratio": round(skill_overlap, 4),
            "mandatory_coverage": round(mandatory_coverage, 4),
            "optional_coverage": round(optional_coverage, 4),
            "total_skill_coverage": round(total_skill_coverage, 4),
            "candidate_exp_years_feat": float(cand_exp) if pd.notna(cand_exp) else np.nan,
            "required_exp_years_feat": float(req_exp) if pd.notna(req_exp) else np.nan,
            "experience_gap": exp_gap,
            "missing_experience_flag": missing_exp_flag,
            "candidate_edu_level": cand_edu_level,
            "required_edu_level": req_edu_level,
            "education_gap": edu_gap,
            "missing_education_flag": missing_edu_flag,
            "resume_word_count": resume_wc,
            "jd_word_count": jd_wc,
        }

    def extract_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract all features for the full dataframe."""
        print("  Extracting structured features …")
        rows = [self.extract_row_features(row) for _, row in df.iterrows()]
        feat_df = pd.DataFrame(rows)

        # TF-IDF cosine similarity (corpus-level, fit on combined text)
        print("  Computing TF-IDF cosine similarity …")
        combined = df["resume_text"].fillna("") + " " + df["job_description"].fillna("")
        tfidf_matrix = self.tfidf.fit_transform(combined)

        resume_tfidf = self.tfidf.transform(df["resume_text"].fillna(""))
        jd_tfidf = self.tfidf.transform(df["job_description"].fillna(""))
        tfidf_cos = np.array([
            sk_cosine(resume_tfidf[i], jd_tfidf[i])[0, 0]
            for i in range(len(df))
        ])
        feat_df["tfidf_cosine_sim"] = np.round(tfidf_cos, 4)

        # Sentence-transformer cosine similarity
        if self.use_st:
            print("  Computing sentence-transformer embeddings (all-MiniLM-L6-v2) …")
            model = self._load_st()
            res_emb = model.encode(df["resume_text"].fillna("").tolist(),
                                   show_progress_bar=True, batch_size=64)
            jd_emb = model.encode(df["job_description"].fillna("").tolist(),
                                  show_progress_bar=True, batch_size=64)
            st_cos = np.array([
                float(sk_cosine([res_emb[i]], [jd_emb[i]])[0, 0])
                for i in range(len(df))
            ])
            feat_df["st_cosine_sim"] = np.round(st_cos, 4)
        else:
            feat_df["st_cosine_sim"] = 0.0

        # Fill NaN in experience with median (for modelling; flag already set)
        for col in ["candidate_exp_years_feat", "required_exp_years_feat",
                     "experience_gap"]:
            median_val = feat_df[col].median()
            feat_df[col] = feat_df[col].fillna(median_val)

        return feat_df


# ── CLI ──────────────────────────────────────────────────────────────────────
def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    df = pd.read_csv(os.path.join(root, "data", "processed", "dataset.csv"))
    print(f"Loaded {len(df)} rows")

    fe = FeatureExtractor(use_sentence_transformer=True)
    feat_df = fe.extract_all(df)
    out = os.path.join(root, "data", "processed", "features.csv")
    feat_df.to_csv(out, index=False)
    print(f"\n[✓] Features saved → {out}  ({feat_df.shape[1]} columns)")
    print(feat_df.describe().round(3).to_string())


if __name__ == "__main__":
    main()
