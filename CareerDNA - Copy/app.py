"""
AI Placement Predictor - main Streamlit app.
Run with: streamlit run app.py
"""

import numpy as np
import pandas as pd
import joblib
import shap
import streamlit as st
import plotly.graph_objects as go

from skill_gap import get_skill_gaps, get_roadmap, IDEAL_PROFILES
from verify import get_repo_quality, verify_credential_link

st.set_page_config(page_title="AI Placement Predictor", layout="wide")

st.markdown(
    """
    <style>
    /* Make the chart toolbar icons (zoom, pan, download, etc.) larger and easier to tap */
    .modebar-btn { transform: scale(1.5); margin: 0 3px; }
    </style>
    """,
    unsafe_allow_html=True,
)

BRANCHES = ["CSE", "ISE", "ECE", "MECH", "CIVIL"]
ROLES = list(IDEAL_PROFILES.keys())


@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    feature_cols = joblib.load("feature_cols.pkl")
    explainer = shap.TreeExplainer(model)
    return model, feature_cols, explainer


model, feature_cols, explainer = load_model()


def build_feature_row(inputs: dict) -> pd.DataFrame:
    """Builds a single-row DataFrame matching the exact column order
    the model was trained on, including one-hot encoded branch."""
    row = {col: 0 for col in feature_cols}
    for key, value in inputs.items():
        if key == "branch":
            branch_col = f"branch_{value}"
            if branch_col in row:
                row[branch_col] = 1
        elif key in row:
            row[key] = value
    return pd.DataFrame([row])[feature_cols]


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Same idea as build_feature_row, but vectorized for a whole
    dataframe of students at once -- used by the TPO dashboard to
    score the entire cohort through the same model as the student view."""
    df_enc = pd.get_dummies(df, columns=["branch"], prefix="branch")
    for col in feature_cols:
        if col not in df_enc.columns:
            df_enc[col] = 0
    return df_enc[feature_cols]


def readiness_bucket(p):
    if p >= 75:
        return "Ready"
    elif p >= 50:
        return "Near-Ready"
    else:
        return "Needs Training"


def get_student_record(student_id: str) -> dict:
    """Looks up the student's profile as uploaded by the college."""
    df = pd.read_csv("data/students.csv")
    match = df[df["student_id"] == student_id]
    if match.empty:
        return {}
    return match.iloc[0].to_dict()


# ---------------------------------------------------------------------
# DEMO LOGIN (hackathon-level auth -- see note below)
# ---------------------------------------------------------------------
# In the real system, the college's TPO office would upload the list of
# enrolled students (so only authorized students can log in), and each
# student would get a unique, securely-generated password -- not a
# shared default, and not stored in plain text. For this 16-hour build,
# we simulate that with a CSV-driven whitelist and one shared demo
# password, which is enough to demonstrate the access-control concept.

@st.cache_resource
def load_student_credentials():
    df = pd.read_csv("data/students.csv")
    # DEMO ONLY: every authorized student shares one default password.
    # A real deployment would issue unique passwords per student.
    return {row["student_id"]: "Welcome@123" for _, row in df.iterrows()}


STUDENT_CREDENTIALS = load_student_credentials()
TPO_CREDENTIALS = {"tpo_admin": "TPO@2026"}  # DEMO ONLY -- hardcoded for testing


def login_gate():
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
        st.session_state.role = None

    if st.session_state.authenticated:
        return

    st.title("AI Placement Predictor — Login")
    st.caption("Access is restricted to students and staff uploaded by the college.")

    login_role = st.radio("I am a:", ["Student", "TPO / Placement Officer"], horizontal=True)
    id_label = "TPO Username" if login_role.startswith("TPO") else "Student ID"
    username = st.text_input(id_label)
    password = st.text_input("Password", type="password")

    if st.button("Log in"):
        if login_role == "Student":
            if STUDENT_CREDENTIALS.get(username) == password:
                st.session_state.authenticated = True
                st.session_state.role = "student"
                st.session_state.student_id = username
                st.rerun()
            else:
                st.error("Invalid Student ID or password, or you're not on the college's authorized list.")
        else:
            if TPO_CREDENTIALS.get(username) == password:
                st.session_state.authenticated = True
                st.session_state.role = "tpo"
                st.rerun()
            else:
                st.error("Invalid TPO credentials.")

    st.divider()
    st.caption(
        "**Demo credentials (for testing only):**  \n"
        "Student — ID: `STU1000`, Password: `Welcome@123`  \n"
        "TPO — Username: `tpo_admin`, Password: `TPO@2026`"
    )
    st.stop()


# ---------------------------------------------------------------------
# STUDENT DIAGNOSTICS VIEW
# ---------------------------------------------------------------------
def render_student_view():
    record = get_student_record(st.session_state.student_id)

    st.header("Student Diagnostics View")
    st.caption("Your profile below is pre-filled from your college's records. Adjust anything that's changed, then get your score.")

    with st.form("student_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Academic")
            branch = st.selectbox(
                "Branch", BRANCHES,
                index=BRANCHES.index(record["branch"]) if record.get("branch") in BRANCHES else 0,
            )
            cgpa = st.slider("CGPA", 4.0, 10.0, float(record.get("cgpa", 7.5)), 0.1)
            tenth = st.slider("10th %", 40, 100, int(record.get("tenth_percentage", 80)))
            twelfth = st.slider("12th %", 40, 100, int(record.get("twelfth_percentage", 78)))
            backlogs = st.number_input("Active backlogs", 0, 10, int(record.get("backlogs", 0)))

        with col2:
            st.subheader("Technical & Practical")
            certifications = st.number_input("Certifications completed", 0, 15, int(record.get("certifications_count", 2)))
            languages = st.number_input("Programming languages known", 0, 10, int(record.get("programming_languages_known", 3)))
            projects = st.number_input("Projects completed", 0, 15, int(record.get("projects_count", 2)))
            internships = st.number_input("Internships completed", 0, 5, int(record.get("internships_count", 0)))
            open_source = st.number_input("Open source contributions", 0, 10, int(record.get("open_source_contributions", 0)))

        with col3:
            st.subheader("Aptitude & Soft Skills")
            aptitude = st.slider("Aptitude score", 0, 100, int(record.get("aptitude_score", 60)))
            coding = st.slider("Coding assessment score", 0, 100, int(record.get("coding_assessment_score", 55)))
            communication = st.slider("Communication score", 0, 100, int(record.get("communication_score", 65)))
            interview = st.slider("Interview rating (1-10)", 1.0, 10.0, float(record.get("interview_rating", 6.5)), 0.1)
            hackathons = st.number_input("Hackathons participated", 0, 10, int(record.get("hackathons_count", 1)))
            leadership = st.checkbox("Held a leadership role", value=bool(record.get("leadership_flag", 0)))

        target_role = st.selectbox(
            "Target role", ROLES,
            index=ROLES.index(record["target_role"]) if record.get("target_role") in ROLES else 0,
        )

        st.subheader("Verification (optional but recommended)")
        student_name = st.text_input("Your full name (used to auto-verify credential links)")
        github_url = st.text_input("GitHub repo link (your best/main project)")
        certification_proof = st.text_input("Certification verification link (e.g. Coursera/NPTEL/AWS/Credly verify page)")
        internship_proof = st.text_input("Internship proof link (offer letter / verification link)")

        submitted = st.form_submit_button("Get my readiness score")

    if submitted:
        inputs = {
            "branch": branch,
            "cgpa": cgpa,
            "tenth_percentage": tenth,
            "twelfth_percentage": twelfth,
            "backlogs": backlogs,
            "certifications_count": certifications,
            "programming_languages_known": languages,
            "projects_count": projects,
            "internships_count": internships,
            "open_source_contributions": open_source,
            "aptitude_score": aptitude,
            "coding_assessment_score": coding,
            "communication_score": communication,
            "interview_rating": interview,
            "hackathons_count": hackathons,
            "leadership_flag": int(leadership),
        }

        X_input = build_feature_row(inputs)
        prediction = float(np.clip(model.predict(X_input)[0], 0, 100))
        status = readiness_bucket(prediction)

        st.divider()
        score_col, status_col = st.columns(2)
        score_col.metric("Placement Probability", f"{prediction:.1f}%")
        status_col.metric("Readiness Status", status)

        # --- SHAP explanation ---
        shap_values = explainer.shap_values(X_input)
        contributions = pd.Series(shap_values[0], index=feature_cols).sort_values(
            key=abs, ascending=False
        )
        top = contributions.head(8)

        fig = go.Figure()

        # actual contribution bars (no legend entry -- colors explained by the dummy traces below)
        fig.add_trace(go.Bar(
            x=top.values,
            y=[f.replace("_", " ").title() for f in top.index],
            orientation="h",
            marker_color=["#2ecc71" if v > 0 else "#e74c3c" for v in top.values],
            showlegend=False,
        ))

        # dummy traces purely to render a bottom color-key legend
        fig.add_trace(go.Bar(x=[None], y=[None], marker_color="#2ecc71", name="Increases your score", showlegend=True))
        fig.add_trace(go.Bar(x=[None], y=[None], marker_color="#e74c3c", name="Decreases your score", showlegend=True))

        fig.update_layout(
            title="What's driving your score",
            xaxis_title="Contribution to score",
            yaxis=dict(autorange="reversed"),
            height=480,
            margin=dict(b=90),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

        # --- Skill gap + roadmap ---
        gaps = get_skill_gaps(inputs, target_role, threshold=0.3)
        roadmap = get_roadmap(gaps)

        st.subheader(f"Skill Gaps for {target_role}")
        if not gaps:
            st.success("No significant gaps found for this role — you're well aligned!")
        else:
            for step in roadmap:
                st.markdown(f"- **{step['area']}**: {step['recommendation']} _(~{step['time_estimate']})_")

        # --- Verification section ---
        st.subheader("Verification")

        if github_url:
            repo_result = get_repo_quality(github_url)
            if "error" in repo_result:
                st.warning(f"Could not verify GitHub repo: {repo_result['error']}")
            else:
                st.success(
                    f"GitHub repo **{repo_result['repo']}** verified — "
                    f"quality score: **{repo_result['quality_score']}/100** "
                    f"({repo_result['stars']} stars, README: {'yes' if repo_result['has_readme'] else 'no'}, "
                    f"languages: {', '.join(repo_result['languages']) or 'none detected'})"
                )
        else:
            st.info("No GitHub link provided — project quality shown is self-reported only.")

        for label, url in [
            ("Certification", certification_proof),
            ("Internship", internship_proof),
        ]:
            if url:
                result = verify_credential_link(url, student_name=student_name)
                vstatus = result["verification_status"]
                if vstatus == "Auto-Verified":
                    st.success(f"{label} link — **{vstatus}**: {result['reason']}")
                elif vstatus.startswith("Link Live"):
                    st.info(f"{label} link — **{vstatus}**: {result['reason']}")
                else:
                    st.warning(f"{label} link — **{vstatus}**: {result['reason']}")
            else:
                st.caption(f"No {label.lower()} proof link submitted.")


# ---------------------------------------------------------------------
# TPO DASHBOARD (built in Phase 5)
# ---------------------------------------------------------------------
def render_tpo_view():
    st.header("TPO Dashboard")
    st.caption("Institution-wide placement readiness, powered by the same model as the Student view.")

    df = pd.read_csv("data/students.csv")
    X_all = build_feature_matrix(df)
    df["predicted_probability"] = np.clip(model.predict(X_all), 0, 100)
    df["predicted_status"] = df["predicted_probability"].apply(readiness_bucket)

    # --- Summary cards ---
    col1, col2, col3 = st.columns(3)
    col1.metric("Overall avg. readiness", f"{df['predicted_probability'].mean():.1f}%")
    needing_training = (df["predicted_status"] == "Needs Training").sum()
    col2.metric("Students needing training", f"{needing_training} / {len(df)}")
    ready_pct = (df["predicted_status"] == "Ready").mean() * 100
    col3.metric("% Ready", f"{ready_pct:.1f}%")

    st.divider()

    # --- Departmental readiness ---
    st.subheader("Departmental Readiness")
    branch_avg = df.groupby("branch")["predicted_probability"].mean().sort_values(ascending=False)

    branch_colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6", "#e74c3c", "#1abc9c", "#f1c40f"]
    bar_colors = [branch_colors[i % len(branch_colors)] for i in range(len(branch_avg))]

    fig1 = go.Figure(go.Bar(
        x=branch_avg.index,
        y=branch_avg.values,
        marker_color=bar_colors,
        text=[f"{v:.1f}%" for v in branch_avg.values],
        textposition="outside",
    ))
    fig1.update_layout(
        yaxis_title="Avg. placement probability (%)",
        xaxis_title="Branch",
        height=420,
        margin=dict(b=60),
    )
    st.plotly_chart(fig1, use_container_width=True, config={"displaylogo": False})

    st.divider()

    # --- Skill deficit heatmap ---
    st.subheader("Institutional Skill Deficit Heatmap")
    st.caption("Shows the % of students in each branch falling below a target competency level.")

    skill_thresholds = {
        "Certifications": ("certifications_count", 2),
        "Projects": ("projects_count", 3),
        "Coding Skill": ("coding_assessment_score", 60),
        "Aptitude": ("aptitude_score", 60),
        "Communication": ("communication_score", 60),
        "Internships": ("internships_count", 1),
    }

    branches_sorted = sorted(df["branch"].unique())
    heatmap_data = []
    for _, (col, thresh) in skill_thresholds.items():
        row = [(df[df["branch"] == b][col] < thresh).mean() * 100 for b in branches_sorted]
        heatmap_data.append(row)

    fig2 = go.Figure(go.Heatmap(
        z=heatmap_data,
        x=branches_sorted,
        y=list(skill_thresholds.keys()),
        colorscale="Reds",
        text=[[f"{v:.0f}%" for v in row] for row in heatmap_data],
        texttemplate="%{text}",
        colorbar=dict(title="% below target"),
    ))
    fig2.update_layout(height=420, xaxis_title="Branch", margin=dict(b=60))
    st.plotly_chart(fig2, use_container_width=True, config={"displaylogo": False})

    skill_labels = list(skill_thresholds.keys())
    max_deficits = {skill: max(row) for skill, row in zip(skill_labels, heatmap_data)}
    top_gap_skill = max(max_deficits, key=max_deficits.get)
    top_gap_row = heatmap_data[skill_labels.index(top_gap_skill)]
    top_gap_branch = branches_sorted[top_gap_row.index(max(top_gap_row))]
    st.caption(
        f"Biggest institutional gap: **{max_deficits[top_gap_skill]:.0f}%** of **{top_gap_branch}** "
        f"students fall below the target for **{top_gap_skill}**."
    )

    st.divider()

    # --- Skill readiness distribution (3-band, dark colors) ---
    st.subheader("Skill Readiness Distribution")
    st.caption("% of the whole cohort falling into each readiness band, per skill area.")

    band_definitions = {
        "Certifications": ("certifications_count", 2, 4),
        "Projects": ("projects_count", 2, 4),
        "Coding Skill": ("coding_assessment_score", 50, 70),
        "Aptitude": ("aptitude_score", 50, 70),
        "Communication": ("communication_score", 50, 70),
        "Internships": ("internships_count", 1, 2),
    }

    band_skill_names = list(band_definitions.keys())
    below_pct, near_pct, above_pct = [], [], []
    for _, (col, low_cut, high_cut) in band_definitions.items():
        s = df[col]
        below_pct.append((s < low_cut).mean() * 100)
        near_pct.append(((s >= low_cut) & (s < high_cut)).mean() * 100)
        above_pct.append((s >= high_cut).mean() * 100)

    fig3 = go.Figure()
    fig3.add_trace(go.Bar(x=band_skill_names, y=below_pct, name="Below Target", marker_color="#922B21"))
    fig3.add_trace(go.Bar(x=band_skill_names, y=near_pct, name="Near Target", marker_color="#B9770E"))
    fig3.add_trace(go.Bar(x=band_skill_names, y=above_pct, name="Above Target", marker_color="#196F3D"))
    fig3.update_layout(
        barmode="group",
        yaxis_title="% of students",
        xaxis_title="Skill area",
        height=460,
        margin=dict(b=90),
        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig3, use_container_width=True, config={"displaylogo": False})

    st.divider()

    # --- Cohort vulnerability filter ---
    st.subheader("Cohort Vulnerability Filter")
    threshold = st.slider("Readiness threshold (%)", 0, 100, 60)
    branch_filter = st.multiselect("Filter by branch", branches_sorted, default=branches_sorted)

    at_risk = df[(df["predicted_probability"] < threshold) & (df["branch"].isin(branch_filter))]
    at_risk_display = (
        at_risk[["student_id", "branch", "target_role", "predicted_probability", "predicted_status"]]
        .sort_values("predicted_probability")
        .round({"predicted_probability": 1})
    )

    st.write(f"**{len(at_risk_display)} student(s)** fall below {threshold}% readiness.")
    st.dataframe(at_risk_display, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------
login_gate()

with st.sidebar:
    st.write(f"Logged in as: **{st.session_state.role}**")

    if st.session_state.role == "student":
        record = get_student_record(st.session_state.student_id)
        if record:
            st.markdown("### Your Profile")
            st.caption("As uploaded by your college")
            st.write(f"**ID:** {record['student_id']}")
            st.write(f"**Branch:** {record['branch']}")
            st.write(f"**CGPA:** {record['cgpa']}")
            st.write(f"**Backlogs:** {record['backlogs']}")
            st.write(f"**Certifications:** {record['certifications_count']}")
            st.write(f"**Projects:** {record['projects_count']}")
            st.write(f"**Internships:** {record['internships_count']}")
            st.write(f"**Target Role (on file):** {record['target_role']}")
            st.divider()

    if st.button("Log out"):
        st.session_state.authenticated = False
        st.session_state.role = None
        st.rerun()

if st.session_state.role == "student":
    render_student_view()
else:
    render_tpo_view()