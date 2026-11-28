    # Dataset Notes — Candidate-Job Suitability

    ## Overview
    - **Total samples**: 1500
    - **Domains**: DevOps, Product/QA, Backend, Data Analyst, Frontend, AI/ML
    - **Label distribution**:
      - 0 (Unsuitable): 534
      - 1 (Partially Suitable): 522
      - 2 (Suitable): 444

    ## Labelling Rules
    1. **Suitable (2)**: Candidate meets ≥90% mandatory skills, experience ≥ required,
       and education ≥ required level.
    2. **Partially Suitable (1)**: Candidate matches 40-89% mandatory skills OR
       has minor experience/education gaps. Missing fields (experience or education)
       default here because absence ≠ confirmed mismatch.
    3. **Unsuitable (0)**: <40% skill overlap, large experience deficit (≥3 yrs),
       or complete domain mismatch.

    ## Edge Cases Injected
    edge_case_type
normal           1128
cross_domain       78
keyword_stuff      78
missing_edu        72
overqualified      72
missing_exp        72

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
    - Random seed: 42
    - Generation script: `src/dataset_builder.py`
