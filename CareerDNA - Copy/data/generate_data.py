"""
Generates a synthetic student dataset for the AI Placement Predictor.
Run this once before training the model: python generate_data.py
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 800  # number of students to generate

BRANCHES = ["CSE", "ISE", "ECE", "MECH", "CIVIL"]

# --- 1. Generate raw feature columns -----------------------------------

data = pd.DataFrame({
    "student_id": [f"STU{1000 + i}" for i in range(N)],
    "branch": np.random.choice(BRANCHES, N, p=[0.35, 0.25, 0.2, 0.1, 0.1]),

    # Academic Track Record
    "cgpa": np.round(np.random.normal(7.5, 0.9, N).clip(4.5, 10), 2),
    "tenth_percentage": np.round(np.random.normal(82, 8, N).clip(50, 100), 1),
    "twelfth_percentage": np.round(np.random.normal(78, 9, N).clip(45, 100), 1),
    "backlogs": np.random.choice([0, 0, 0, 0, 1, 1, 2, 3], N),

    # Technical Competencies
    "certifications_count": np.random.poisson(2, N).clip(0, 8),
    "programming_languages_known": np.random.poisson(3, N).clip(1, 8),

    # Practical Experience
    "projects_count": np.random.poisson(2.5, N).clip(0, 10),
    "internships_count": np.random.choice([0, 0, 1, 1, 1, 2], N),
    "open_source_contributions": np.random.poisson(0.5, N).clip(0, 5),

    # Aptitude & Problem Solving
    "aptitude_score": np.round(np.random.normal(65, 15, N).clip(20, 100), 1),
    "coding_assessment_score": np.round(np.random.normal(60, 18, N).clip(10, 100), 1),

    # Soft Skills & Communication
    "communication_score": np.round(np.random.normal(70, 12, N).clip(20, 100), 1),
    "interview_rating": np.round(np.random.normal(6.5, 1.5, N).clip(1, 10), 1),

    # Extracurricular Activities
    "hackathons_count": np.random.poisson(1, N).clip(0, 6),
    "leadership_flag": np.random.choice([0, 1], N, p=[0.7, 0.3]),
})

# --- 2. Build placement_probability as a weighted formula + noise ------
# Weights are illustrative -- they encode which factors should matter most,
# so that when SHAP explains a prediction later, the explanation actually
# makes intuitive sense (e.g. internships and CGPA carry real weight).

# Branch effect: without this, branch has no real relationship to the
# outcome, so departmental readiness averages end up nearly identical
# and the TPO dashboard's readiness chart looks flat. This gives each
# branch a real (if modest) baseline difference to reflect.
BRANCH_MODIFIER = {
    "CSE": 8,
    "ISE": 5,
    "ECE": 0,
    "MECH": -5,
    "CIVIL": -8,
}
branch_effect = data["branch"].map(BRANCH_MODIFIER)

raw_score = (
    data["cgpa"] * 6
    + data["certifications_count"] * 3
    + data["projects_count"] * 2.5
    + data["internships_count"] * 8
    + data["aptitude_score"] * 0.25
    + data["coding_assessment_score"] * 0.25
    + data["communication_score"] * 0.15
    + data["interview_rating"] * 2
    + data["hackathons_count"] * 1.5
    + data["leadership_flag"] * 4
    + data["open_source_contributions"] * 2
    - data["backlogs"] * 6
    + branch_effect
)

# Normalize to a 0-100 range, then add random noise so it isn't a
# perfectly deterministic formula (real data is never that clean)
score_norm = (raw_score - raw_score.min()) / (raw_score.max() - raw_score.min()) * 100
noise = np.random.normal(0, 5, N)
data["placement_probability"] = np.round((score_norm + noise).clip(2, 98), 1)


def readiness_bucket(p):
    if p >= 75:
        return "Ready"
    elif p >= 50:
        return "Near-Ready"
    else:
        return "Needs Training"


data["readiness_status"] = data["placement_probability"].apply(readiness_bucket)


def assign_target_role(row):
    if row["coding_assessment_score"] >= 65 and row["projects_count"] >= 3:
        return "Full-Stack Developer"
    elif row["aptitude_score"] >= 70:
        return "Data Analyst"
    elif row["certifications_count"] >= 3:
        return "Cloud/DevOps Engineer"
    else:
        return "QA Specialist"


data["target_role"] = data.apply(assign_target_role, axis=1)

# --- 3. Save ------------------------------------------------------------

data.to_csv("students.csv", index=False)
print(f"Generated {len(data)} student records -> students.csv")
print(data.head(10).to_string(index=False))
print("\nReadiness status distribution:")
print(data["readiness_status"].value_counts())