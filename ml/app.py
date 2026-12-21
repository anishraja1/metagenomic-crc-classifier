import altair as alt
import pandas as pd
from pathlib import Path
import pickle
import streamlit as st
from tempfile import TemporaryDirectory

from prepare_dataset import prepare_dataset
from random_forest import classify_forest, predict_probability_forest

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Load the trained model and feature list
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("features.pkl", "rb") as f:
    features = pickle.load(f)

st.set_page_config(
    page_title="Metagenomic CRC Classifier",
    layout="wide"
)

st.title("Metagenomic Colorectal Cancer Classifier")

st.warning(
    "This application is intended for research and educational purposes only. "
    "It has not been clinically validated and should not be used for medical diagnosis."
)

prediction_tab, performance_tab = st.tabs(["Prediction", "Model Performance"])

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Sample upload and classification
with prediction_tab:
    upload_mode = st.radio("Upload type", ["Files", "Directory"])

    uploaded_files = st.file_uploader(
        "Upload MetaPhlAn profiles",
        type=["txt"],
        accept_multiple_files="directory" if upload_mode == "Directory" else True
    )

    if uploaded_files:
        # Temporarily store uploaded taxonomic profiles
        with TemporaryDirectory() as directory:
            for file in uploaded_files:
                original = Path(file.name)
                if upload_mode == "Directory":
                    sample_id = original.parent.parent.name
                else:
                    sample_id = original.stem
                path = Path(directory) / f"{sample_id}.txt"
                if path.exists():
                    st.error(f"Duplicate sample name: {sample_id}")
                    st.stop()
                path.write_bytes(file.getbuffer())
            X, _ = prepare_dataset(directory)
        # Align uploaded profiles with the features used during training
        X = X.reindex(columns=features, fill_value=0)

        observations = X.values.tolist()
        predictions = classify_forest(model, observations)
        scores = predict_probability_forest(model, observations)

        results = pd.DataFrame({
            "Sample": X.index,
            "Prediction": ["CRC" if p == 1.0 else "Healthy" for p in predictions],
            "CRC Prediction Score": scores
        })

        st.subheader("Prediction Results")

        st.dataframe(
            results,
            hide_index=True,
            column_config={
                "CRC Prediction Score": st.column_config.NumberColumn(
                    help="Proportion of decision trees predicting colorectal cancer. This is not a clinical probability of disease.",
                    format="%.2f"
                )
            }
        )
        if len(results) > 1:
            chart = alt.Chart(results).mark_bar().encode(
                x=alt.X("CRC Prediction Score:Q", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("Sample:N"),
                color=alt.Color(
                    "Prediction:N",
                    scale=alt.Scale(
                        domain=["Healthy", "CRC"],
                        range=["#3AC73F", "#D63A34"]
                    )
                ),
                tooltip=["Sample", "Prediction", "CRC Prediction Score"]
            ).properties(title="CRC Prediction Scores by Sample")
            st.altair_chart(chart, width="stretch")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Model evaluation results and feature importance
with performance_tab:
    st.subheader("Random Forest Performance")

    metrics = pd.DataFrame({
        "Metric": ["Accuracy", "Sensitivity", "Specificity", "ROC AUC"],
        "Cross-Validation": [0.6351, 0.6220, 0.6488, 0.6974],
        "Independent Validation": [0.6697, 0.7600, 0.5932, 0.7481]
    })

    st.dataframe(metrics, hide_index=True)

    st.subheader("Confusion Matrices")
    col1, col2 = st.columns(2)

    col1.image("plots/cv_matrix.png")
    col2.image("plots/validation_matrix.png")

    st.subheader("ROC Curves")
    col1, col2 = st.columns(2)

    col1.image("plots/cv_roc.png")
    col2.image("plots/validation_roc.png")

    st.subheader("Top 20 Species by Permutation Importance")

    importance = pd.read_csv("feature_importance.csv")
    importance = importance.nlargest(20, "Importance")

    importance["Species"] = (
        importance["Species"]
        .str.split("s__").str[-1]
        .str.replace("_", " ")
    )

    chart = alt.Chart(importance).mark_bar().encode(
        x=alt.X("Importance:Q", title="Permutation Importance"),
        y=alt.Y(
            "Species:N",
            sort="-x",
            axis=alt.Axis(labelLimit=400)
        ),
        tooltip=["Species", "Importance"]
    ).properties(height=500)

    st.altair_chart(chart, width="stretch")