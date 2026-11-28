# EDA Findings — Candidate-Job Suitability Dataset

## Finding 1
Class distribution: Unsuitable=534 (35.6%), Partial=522 (34.8%), Suitable=444 (29.6%). Domains are roughly balanced at ~250 samples each.

## Finding 2
Mean skill overlap ratio: Unsuitable=0.24, Partial=0.64, Suitable=1.00. Strong separation confirms skill overlap is a key discriminator.

## Finding 3
Median experience gap: Unsuitable=-3.0, Partial=-2.0, Suitable=2.0. Unsuitable candidates have a large negative gap; suitable ones meet or exceed requirements.

## Finding 4
360 samples have missing info (exp or edu) — most labelled Partial (1). 318 confirmed mismatches are labelled Unsuitable (0). This validates the labelling rule: absence ≠ mismatch.

## Finding 5
Keyword-stuffed resumes (n=78) have high word counts (mean=47) but are all labelled Unsuitable. They show artificially high skill overlap ratios despite 0 experience, confirming that word count alone is an unreliable feature without experience context.

