
import streamlit as st
import pandas as pd
import plotly.express as px

from model import (
    FEATURES,
    generate_sample_data,
    train_models,
    predict_risk
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: #0b1120;
}

[data-testid="stMetric"] {
    background: #172338;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #26364f;
}

h1, h2, h3, p, label {
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background: #111c30;
}

.stButton button {
    border-radius: 8px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DATA AND MODEL TRAINING
# --------------------------------------------------

@st.cache_resource
def load_project(uploaded_bytes):

    if uploaded_bytes is None:
        dataset = generate_sample_data()

    else:
        from io import BytesIO
        dataset = pd.read_csv(BytesIO(uploaded_bytes))

    return train_models(dataset)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🎓 Student AI")
st.sidebar.caption("Academic Intelligence Platform")

uploaded_file = st.sidebar.file_uploader(
    "Upload training CSV",
    type=["csv"],
    help="CSV must contain the five input columns and final_score."
)

uploaded_bytes = (
    uploaded_file.getvalue()
    if uploaded_file is not None
    else None
)

try:
    project = load_project(uploaded_bytes)

except Exception as error:
    st.error(f"Dataset error: {error}")
    st.info("Check the required CSV columns and data values.")
    st.stop()

data = project["data"]
model = project["best_model"]
best_name = project["best_name"]
results = project["results"]

st.sidebar.success(f"Best model: {best_name}")

if uploaded_bytes is None:
    st.sidebar.info("Using demonstration data.")
else:
    st.sidebar.success("Using uploaded student data.")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Student Prediction",
        "Batch Prediction",
        "Risk Analysis",
        "Model Evaluation"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Student Performance AI | Advanced Edition")


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.title("🎓 Student Performance Intelligence")
    st.caption("Machine Learning Powered Academic Analytics")

    total = len(data)
    average = data["final_score"].mean()
    attendance = data["attendance"].mean()

    risk_count = sum(
        predict_risk(score) == "High Risk"
        for score in model.predict(data[FEATURES])
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Students", total)
    c2.metric("Average Score", f"{average:.1f}/100")
    c3.metric("Average Attendance", f"{attendance:.1f}%")
    c4.metric("High Risk Students", risk_count)

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.subheader("Score Distribution")

        fig = px.histogram(
            data,
            x="final_score",
            nbins=20,
            color_discrete_sequence=["#38bdf8"]
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Attendance vs Score")

        fig = px.scatter(
            data,
            x="attendance",
            y="final_score",
            color="previous_gpa",
            hover_data=["study_hours", "internal_marks"]
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Student Dataset")

    st.dataframe(data, use_container_width=True)

    st.download_button(
        "Download Student Dataset",
        data.to_csv(index=False).encode("utf-8"),
        file_name="student_dataset.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# INDIVIDUAL STUDENT PREDICTION
# --------------------------------------------------

elif page == "Student Prediction":

    st.title("🔮 Student Performance Prediction")
    st.write("Enter student information to estimate academic performance.")

    with st.form("prediction_form"):

        c1, c2 = st.columns(2)

        with c1:
            attendance = st.slider(
                "Attendance (%)", 0, 100, 80
            )

            internal = st.slider(
                "Internal Marks", 0, 100, 70
            )

            assignment = st.slider(
                "Assignment Completion (%)", 0, 100, 80
            )

        with c2:
            hours = st.slider(
                "Daily Study Hours", 0, 12, 4
            )

            gpa = st.slider(
                "Previous GPA", 0.0, 10.0, 7.5
            )

        submitted = st.form_submit_button(
            "Predict Academic Performance",
            type="primary"
        )

    if submitted:

        student = pd.DataFrame([{
            "attendance": attendance,
            "internal_marks": internal,
            "assignment": assignment,
            "study_hours": hours,
            "previous_gpa": gpa
        }])

        prediction = float(model.predict(student)[0])
        prediction = max(0, min(100, prediction))

        risk = predict_risk(prediction)

        st.markdown("---")
        st.subheader("Prediction Results")

        c1, c2 = st.columns(2)

        c1.metric(
            "Estimated Final Score",
            f"{prediction:.2f}/100"
        )

        c2.metric("Academic Risk", risk)

        st.progress(int(prediction))

        if risk == "Low Risk":
            st.success("Good projected performance.")

        elif risk == "Medium Risk":
            st.warning("This student may benefit from additional academic support.")

        else:
            st.error("This student may require early academic intervention.")

        st.caption(
            f"Prediction generated using {best_name}. "
            "This is an estimate, not a guaranteed result."
        )


# --------------------------------------------------
# BATCH PREDICTION
# --------------------------------------------------

elif page == "Batch Prediction":

    st.title("📂 Batch Student Prediction")

    st.write(
        "Upload a CSV containing multiple students. "
        "The system will predict their scores and risk categories."
    )

    template = pd.DataFrame(columns=FEATURES)

    st.download_button(
        "Download Batch CSV Template",
        template.to_csv(index=False).encode("utf-8"),
        file_name="batch_template.csv",
        mime="text/csv"
    )

    batch_file = st.file_uploader(
        "Upload student prediction CSV",
        type=["csv"],
        key="batch_upload"
    )

    if batch_file is not None:

        try:
            batch = pd.read_csv(batch_file)

            missing = [
                column for column in FEATURES
                if column not in batch.columns
            ]

            if missing:
                st.error(
                    "Missing columns: " + ", ".join(missing)
                )

            else:
                batch = batch[FEATURES].apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if batch.isnull().any().any():
                    st.error("CSV contains missing or non-numeric values.")

                elif not all([
                    batch["attendance"].between(0, 100).all(),
                    batch["internal_marks"].between(0, 100).all(),
                    batch["assignment"].between(0, 100).all(),
                    batch["study_hours"].between(0, 24).all(),
                    batch["previous_gpa"].between(0, 10).all()
                ]):
                    st.error("Some input values are outside the allowed ranges.")

                else:
                    predictions = model.predict(batch)

                    batch["Predicted Score"] = predictions.clip(0, 100)

                    batch["Risk Level"] = batch[
                        "Predicted Score"
                    ].apply(predict_risk)

                    st.success(
                        f"Successfully predicted {len(batch)} students."
                    )

                    st.dataframe(
                        batch.round(2),
                        use_container_width=True
                    )

                    st.download_button(
                        "Download Prediction Report",
                        batch.to_csv(index=False).encode("utf-8"),
                        file_name="student_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as error:
            st.error(f"Unable to process CSV: {error}")


# --------------------------------------------------
# RISK ANALYSIS
# --------------------------------------------------

elif page == "Risk Analysis":

    st.title("⚠️ Academic Risk Analysis")

    analysis = data.copy()

    analysis["Predicted Score"] = model.predict(
        analysis[FEATURES]
    ).clip(0, 100)

    analysis["Risk Level"] = analysis[
        "Predicted Score"
    ].apply(predict_risk)

    counts = (
        analysis["Risk Level"]
        .value_counts()
        .reindex(
            ["Low Risk", "Medium Risk", "High Risk"],
            fill_value=0
        )
        .reset_index()
    )

    counts.columns = ["Risk Level", "Students"]

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Risk Distribution")

        fig = px.pie(
            counts,
            names="Risk Level",
            values="Students",
            hole=0.45
        )

        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Risk Count")

        fig = px.bar(
            counts,
            x="Risk Level",
            y="Students",
            color="Risk Level"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Students Requiring Attention")

    high_risk = analysis[
        analysis["Risk Level"] == "High Risk"
    ]

    if high_risk.empty:
        st.success("No high-risk students identified by this model.")
    else:
        st.dataframe(
            high_risk,
            use_container_width=True
        )

    st.download_button(
        "Download Risk Analysis",
        analysis.to_csv(index=False).encode("utf-8"),
        file_name="risk_analysis.csv",
        mime="text/csv"
    )

    st.caption(
        "Risk levels are based on predicted score thresholds, "
        "not a clinical or validated academic-risk assessment."
    )


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

elif page == "Model Evaluation":

    st.title("🧠 Machine Learning Model Evaluation")

    st.write(
        "Three regression algorithms are trained and compared "
        "using the same test split."
    )

    st.subheader("Algorithm Comparison")

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    st.success(f"Selected model: {best_name}")

    left, right = st.columns(2)

    with left:
        st.subheader("Model MAE Comparison")

        fig = px.bar(
            results,
            x="Model",
            y="MAE",
            color="Model"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Model R² Comparison")

        fig = px.bar(
            results,
            x="Model",
            y="R2 Score",
            color="Model"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature Importance")

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=True
    )

    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        title=f"Feature Importance - {best_name}"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "MAE measures average prediction error. "
        "R² measures how much variation in the test scores "
        "is explained by the model. Neither metric guarantees "
        "performance on new real-world students."
    )

    st.caption(
        f"Test records: {project['test_rows']} | "
        f"Training records: {len(data) - project['test_rows']}"
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")
st.caption(
    "Student Performance AI | Machine Learning | "
    "Academic Analytics | Advanced Edition"
)
