# CareerDNA 🧬 — AI Placement Predictor

An explainable placement-readiness tool for colleges. Students see how ready they are, why, and what to fix. Placement officers see where the whole cohort is falling short.

Built in 16 hours at [hackathon name, year]. The idea behind it: AI should help people make decisions, not make them for them, so every score comes with the reasons behind it.

## What it does

**For students**
- Logs in with a college-issued Student ID, with the profile pre-filled from college records
- Predicts a placement probability (0–100%) and a status: Ready, Near-Ready, or Needs Training
- Uses SHAP to show which factors pushed the score up or down
- Finds skill gaps for a chosen target role and gives a roadmap with time estimates
- Checks a GitHub repo's quality score and verifies certification or internship links

**For TPO / placement officers**
- Overall readiness, number of students needing training, and % ready
- Readiness by department
- Skill deficit heatmap by branch
- Skill readiness bands (below, near, above target) across the cohort
- A filter to list at-risk students by readiness threshold and branch

## How the skill-gap analysis works

Each target role has an "ideal" benchmark profile. The app compares the student's profile against it across 11 areas: CGPA, certifications, programming languages, projects, internships, coding score, aptitude, communication, interview rating, hackathons, and backlogs. Any shortfall becomes a gap, sorted by size, and each gap gets a concrete recommendation with a time estimate (for example, "Practice coding assessments on LeetCode/HackerRank, ~3-4 weeks"). Backlogs work the other way round: fewer is better.

**Supported target roles:** Full-Stack Developer, Data Analyst, Cloud/DevOps Engineer, QA Specialist

Want a new role? Add an entry to `IDEAL_PROFILES` in `skill_gap.py`.

## How verification works

Self-reported numbers are easy to inflate, so the app does light, automatic checks on the links students submit. Anything it can't confirm gets flagged for a human instead of being silently accepted or rejected.

**GitHub repo quality score (0–100)**, pulled live from GitHub's public API:

| Signal | Points |
|--------|--------|
| Stars | up to 20 |
| Forks | up to 10 |
| Has a README | 20 |
| Pushed in the last 180 days | 20 |
| Language diversity (up to 3 languages) | up to 30 |

**Certification and internship links** are checked in three steps:
1. The link must be live (it follows redirects).
2. If the student gave their name, it looks for the name on the page. One missing word is tolerated, for a middle initial or formatting differences.
3. The result is one of **Auto-Verified**, **Link Live (name not checked)**, or **Needs Manual Review**.

Pages that load their content with JavaScript can't be read this way. The app detects those and sends them to manual review instead of guessing.

**What this does and doesn't prove:** "Auto-Verified" means the link works and the student's name appears on the page. It's a quick signal, not proof of authenticity, and the final call stays with the TPO. LinkedIn isn't scraped, since it has no public API for this and scraping goes against its terms.

For a higher GitHub rate limit (60 → 5,000 requests/hour), set a `GITHUB_TOKEN` environment variable. It's optional.

## About the data

`data/students.csv` is synthetic, created with `data/generate_data.py`. There are no real student records here. Since this was a hackathon build, the model and dashboards are a working demo of the idea. Retrain on real placement data before relying on the predictions.

To regenerate the data and retrain:

```bash
python data/generate_data.py
python train_model.py
```

## Tech stack

Python, scikit-learn and joblib (tree-based model), SHAP, pandas and NumPy, Streamlit, Plotly, requests

## Getting started

```bash
git clone https://github.com/sajna567/CAREERDNA1.git
cd CAREERDNA1/"CareerDNA - Copy"
pip install -r requirements.txt
streamlit run app.py
```

## Demo login

| Role | Username | Password |
|------|----------|----------|
| Student | `STU1000` | `Welcome@123` |
| TPO | `tpo_admin` | `TPO@2026` |

These are demo credentials only. A real deployment would issue a unique password per student, store them hashed, and have the TPO office upload the authorized student list.

## Project structure

```
CareerDNA - Copy/
├── app.py              # Streamlit app: login, student view, TPO dashboard
├── skill_gap.py        # Skill gaps and learning roadmap per target role
├── verify.py           # GitHub repo quality and credential link checks
├── train_model.py      # Trains the model
├── model.pkl           # Trained model
├── feature_cols.pkl    # Feature order the model expects
├── data/
│   ├── generate_data.py  # Creates the synthetic student dataset
│   └── students.csv
└── requirements.txt
```

## Screenshots

[Add student view and TPO dashboard screenshots]

## What's next

- Unique, hashed passwords per student
- [Your next improvement]

## About me

Built by Sajna, a final-year Information Science and Engineering student in Mangaluru, working on machine learning and intelligent applications.

[LinkedIn](https://www.linkedin.com/in/sajna-b-bhandary-226713310) · [GitHub](https://github.com/sajna567)
