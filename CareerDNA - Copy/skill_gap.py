"""
Skill gap analysis and roadmap generation for the AI Placement Predictor.
Compares a student's profile against an "ideal" benchmark profile for their
target role, and generates a phased upskilling roadmap for any gaps found.
"""

import pandas as pd

# Ideal benchmark profile per career track.
# For most features, higher is better and a gap = ideal - actual (positive = deficit).
# backlogs is the exception: lower is better, so gap = actual - ideal.
IDEAL_PROFILES = {
    "Full-Stack Developer": {
        "cgpa": 7.5, "certifications_count": 3, "programming_languages_known": 4,
        "projects_count": 4, "internships_count": 1, "coding_assessment_score": 70,
        "aptitude_score": 60, "communication_score": 65, "interview_rating": 7,
        "hackathons_count": 2, "backlogs": 0,
    },
    "Data Analyst": {
        "cgpa": 7.5, "certifications_count": 3, "programming_languages_known": 3,
        "projects_count": 3, "internships_count": 1, "coding_assessment_score": 55,
        "aptitude_score": 75, "communication_score": 65, "interview_rating": 7,
        "hackathons_count": 1, "backlogs": 0,
    },
    "Cloud/DevOps Engineer": {
        "cgpa": 7.0, "certifications_count": 4, "programming_languages_known": 3,
        "projects_count": 3, "internships_count": 1, "coding_assessment_score": 55,
        "aptitude_score": 55, "communication_score": 60, "interview_rating": 6.5,
        "hackathons_count": 1, "backlogs": 0,
    },
    "QA Specialist": {
        "cgpa": 7.0, "certifications_count": 2, "programming_languages_known": 2,
        "projects_count": 2, "internships_count": 1, "coding_assessment_score": 45,
        "aptitude_score": 55, "communication_score": 70, "interview_rating": 7,
        "hackathons_count": 1, "backlogs": 0,
    },
}

# Human-readable recommendations + time estimates for each feature gap
RECOMMENDATIONS = {
    "cgpa": ("Focus on raising CGPA in upcoming semester exams", "Ongoing"),
    "certifications_count": ("Complete a relevant certification (AWS/Azure/Google for cloud roles, SQL/Excel for analyst roles)", "3-4 weeks"),
    "programming_languages_known": ("Learn one additional programming language relevant to your target role", "3-5 weeks"),
    "projects_count": ("Build one more project demonstrating your target role's core skills", "2-3 weeks"),
    "internships_count": ("Apply for a relevant internship or virtual internship program", "4-8 weeks"),
    "coding_assessment_score": ("Practice coding assessments on LeetCode/HackerRank", "3-4 weeks"),
    "aptitude_score": ("Practice quantitative and logical reasoning question sets daily", "2-3 weeks"),
    "communication_score": ("Join a communication/soft-skills workshop or practice mock interviews", "2-3 weeks"),
    "interview_rating": ("Do 2-3 mock interviews with seniors or a placement cell mentor", "1-2 weeks"),
    "hackathons_count": ("Participate in at least one hackathon before placement season", "1 event"),
    "backlogs": ("Clear pending backlogs before placement season begins", "Priority"),
}


def get_skill_gaps(student: dict, role: str, threshold: float = 0.0) -> list:
    """
    Compares a student's profile to the ideal profile for `role`.
    Returns a list of gaps, each as {feature, actual, ideal, deficit},
    sorted by largest deficit first.
    """
    ideal = IDEAL_PROFILES[role]
    gaps = []

    for feature, ideal_value in ideal.items():
        actual_value = student[feature]

        if feature == "backlogs":
            deficit = actual_value - ideal_value  # lower is better
        else:
            deficit = ideal_value - actual_value  # higher is better

        if deficit > threshold:
            gaps.append({
                "feature": feature,
                "actual": actual_value,
                "ideal": ideal_value,
                "deficit": round(deficit, 2),
            })

    gaps.sort(key=lambda g: g["deficit"], reverse=True)
    return gaps


def get_roadmap(gaps: list) -> list:
    """Converts skill gaps into actionable recommendations with time estimates."""
    roadmap = []
    for gap in gaps:
        recommendation, time_estimate = RECOMMENDATIONS.get(
            gap["feature"], ("Work on improving this area", "TBD")
        )
        roadmap.append({
            "area": gap["feature"].replace("_", " ").title(),
            "recommendation": recommendation,
            "time_estimate": time_estimate,
        })
    return roadmap


if __name__ == "__main__":
    # Quick demo using one student from the generated dataset
    df = pd.read_csv("data/students.csv")
    sample = df.iloc[0].to_dict()
    role = sample["target_role"]

    print(f"Student: {sample['student_id']} | Target role: {role}")

    gaps = get_skill_gaps(sample, role)
    print(f"\nFound {len(gaps)} skill gap(s):")
    for g in gaps:
        print(f"  {g['feature']}: actual={g['actual']}, ideal={g['ideal']}, deficit={g['deficit']}")

    roadmap = get_roadmap(gaps)
    print("\nPersonalized roadmap:")
    for step in roadmap:
        print(f"  - {step['area']}: {step['recommendation']} (~{step['time_estimate']})")
