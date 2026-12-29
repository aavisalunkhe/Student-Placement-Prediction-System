"""Local student placement prediction interface."""

from pathlib import Path

import joblib
import streamlit as st

from placement import CATEGORICAL, FEATURES, NUMERICAL, RESULTS, placement_prediction


LABELS = {
    "age": "Age", "cgpa": "CGPA", "internships_count": "Internships",
    "projects_count": "Projects", "certifications_count": "Certifications",
    "coding_skill_score": "Coding skill score", "aptitude_score": "Aptitude score",
    "communication_skill_score": "Communication skill score", "logical_reasoning_score": "Logical reasoning score",
    "hackathons_participated": "Hackathons participated in", "github_repos": "GitHub repositories",
    "linkedin_connections": "LinkedIn connections", "mock_interview_score": "Mock interview score",
    "attendance_percentage": "Attendance (%)", "backlogs": "Backlogs",
    "extracurricular_score": "Extracurricular score", "leadership_score": "Leadership score",
    "sleep_hours": "Sleep hours per day", "study_hours_per_day": "Study hours per day",
    "gender": "Gender", "branch": "Branch", "college_tier": "College tier",
    "volunteer_experience": "Volunteer experience",
}
COUNT_FIELDS = {"age", "internships_count", "projects_count", "certifications_count", "hackathons_participated",
                "github_repos", "linkedin_connections", "backlogs"}
ACTIONABLE = {
    "coding_skill_score": "Practise coding with structured exercises.",
    "aptitude_score": "Work through timed aptitude practice.",
    "communication_skill_score": "Practise explaining technical ideas and giving presentations.",
    "logical_reasoning_score": "Practise reasoning and problem-solving questions.",
    "mock_interview_score": "Arrange mock interviews and review the feedback.",
    "internships_count": "Explore relevant internship opportunities.",
    "projects_count": "Build or improve practical projects that demonstrate your skills.",
    "certifications_count": "Consider relevant certifications where they build useful skills.",
}


@st.cache_resource
def get_bundle():
    return joblib.load(RESULTS / "placement_model.joblib")


st.set_page_config(page_title="Student Placement Prediction", layout="wide")
st.title("Student Placement Prediction")
st.write("Enter a student's information to estimate placement probability.")
if not (RESULTS / "placement_model.joblib").exists():
    st.error("The trained model is missing. Run `python placement.py` first.")
    st.stop()

bundle = get_bundle()
values = {}
with st.form("student_form"):
    st.subheader("Student details")
    left, right = st.columns(2)
    for index, feature in enumerate(FEATURES):
        with (left if index % 2 == 0 else right):
            if feature in CATEGORICAL:
                options = bundle["categories"][feature]
                values[feature] = st.selectbox(LABELS[feature], options,
                                               index=options.index(bundle["reference"][feature]))
            else:
                low, high = bundle["ranges"][feature]
                default = bundle["reference"][feature]
                if feature in COUNT_FIELDS:
                    values[feature] = st.number_input(LABELS[feature], min_value=int(low), max_value=int(high),
                                                      value=int(round(default)), step=1)
                else:
                    values[feature] = st.number_input(LABELS[feature], min_value=float(low), max_value=float(high),
                                                      value=float(default), step=0.1, format="%.2f")
    submitted = st.form_submit_button("Predict placement")

if submitted:
    result = placement_prediction(bundle, values)
    st.subheader("Prediction")
    st.metric("Estimated placement probability", f"{result['probability']:.1%}")
    st.write(f"Predicted status **{result['status']}**")
    st.write(f"Probability category **{result['category']}**")
    st.caption("High ≥ 70%, Moderate 40–70%, Low < 40%. The status follows the model's class decision.")
    st.subheader("Factors affecting this estimate")
    st.caption("Each value is compared with the training median or most common category, one feature at a time. These changes do not establish causation.")
    for effect in result["effects"][:6]:
        change = 100 * effect["probability_change"]
        st.write(f"{LABELS[effect['feature']]} · {change:+.2f} percentage points")
    suggestions = [text for feature, text in ACTIONABLE.items() if values[feature] < bundle["reference"][feature]]
    if suggestions:
        st.subheader("Preparation ideas")
        for suggestion in suggestions[:4]:
            st.write(f"- {suggestion}")
    st.info("This estimate is uncertain. Use it for supportive discussion and preparation planning, with individual review.")
